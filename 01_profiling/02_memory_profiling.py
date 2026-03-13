#!/usr/bin/env python3
"""
02_memory_profiling.py
======================
Track peak memory, allocation timeline, and memory breakdown for a small
GPT-2-style transformer during inference.

WHY THIS FILE EXISTS
--------------------
On edge devices with 12-16 GB shared LPDDR, the AI workload might only get
4-6 GB.  If your model + activations + KV cache don't fit, you're dead in
the water -- no amount of compute optimization helps.

Memory profiling answers the question: "Do we even fit?"

This script breaks memory into three categories:
  1. **Weights** (static) -- the model parameters themselves
  2. **Activations** (dynamic) -- intermediate tensors during forward pass
  3. **KV Cache** (growing) -- key/value tensors that grow with sequence length

Understanding this breakdown is critical because each category has different
optimization strategies:
  - Weights: quantize (INT8/INT4) to shrink by 2-4x
  - Activations: use activation checkpointing or smaller batch sizes
  - KV Cache: use GQA, MQA, or sliding-window attention

MAPPING TO TRAINIUM / NEURON SDK
---------------------------------
On Trainium, HBM is 32 GB per chip.  Memory pressure comes from large batch
sizes during training.  The profiling approach is the same: measure each
category, identify the dominant one, and apply targeted optimization.

MAPPING TO QUALCOMM EDGE
--------------------------
On a Snapdragon 8 Gen 3, the shared LPDDR5X is ~16 GB total, but the OS,
display, and other apps consume most of it.  The AI runtime might get 4-6 GB.
This profile tells us exactly how much we need and where it goes.
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model definition (same architecture as script 01, kept self-contained)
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


class CausalSelfAttention(nn.Module):
    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.qkv_proj = nn.Linear(config.hidden_dim, 3 * config.hidden_dim, bias=False)
        self.out_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer("causal_mask", mask.view(1, 1, config.max_seq_len, config.max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        n_heads, head_dim = self.config.n_heads, self.config.head_dim
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, n_heads, head_dim).transpose(1, 2)
        k = k.view(B, T, n_heads, head_dim).transpose(1, 2)
        v = v.view(B, T, n_heads, head_dim).transpose(1, 2)
        scale = 1.0 / math.sqrt(head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = attn.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_dim, config.ffn_dim, bias=False)
        self.fc2 = nn.Linear(config.ffn_dim, config.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.hidden_dim)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class SmallGPT(nn.Module):
    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.hidden_dim)
        self.head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.head.weight = self.token_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Memory tracking utilities
# ---------------------------------------------------------------------------

@dataclass
class MemorySnapshot:
    """A point-in-time snapshot of memory usage.

    WHY capture snapshots at specific points?  Because memory usage changes
    dramatically during a forward pass:
      - Before forward: only weights are allocated
      - During forward: activations accumulate (layer by layer)
      - After forward: activations may be freed (if no grad is needed)
      - During decode: KV cache grows with each generated token

    Capturing snapshots at these transition points gives us the full picture.
    """
    label: str
    allocated_bytes: int
    reserved_bytes: int = 0  # PyTorch memory pool reservation (CUDA only)
    timestamp_ms: float = 0.0

    @property
    def allocated_mb(self) -> float:
        return self.allocated_bytes / (1024 * 1024)


@dataclass
class MemoryBreakdown:
    """Structured breakdown of memory by category.

    WHY separate weights/activations/kv_cache?  Because each has a different
    optimization strategy:

      - Weights:      Quantize (INT8 saves 2x, INT4 saves 4x)
      - Activations:  Reduce batch size, use checkpointing, or operator fusion
      - KV Cache:     Use GQA/MQA, quantize KV cache, or use sliding window
    """
    weights_bytes: int = 0
    buffers_bytes: int = 0  # Non-parameter buffers (e.g., causal mask)
    activation_peak_bytes: int = 0
    kv_cache_bytes: int = 0
    total_peak_bytes: int = 0

    def print_report(self) -> None:
        total = max(self.total_peak_bytes, 1)  # avoid division by zero
        print(f"\n  {'Category':<25} {'Size (MB)':>10} {'% of Total':>12}")
        print("  " + "-" * 49)
        for label, val in [
            ("Model Weights", self.weights_bytes),
            ("Buffers (masks, etc.)", self.buffers_bytes),
            ("Activations (peak)", self.activation_peak_bytes),
            ("KV Cache", self.kv_cache_bytes),
        ]:
            pct = val / total * 100
            print(f"  {label:<25} {val / 1024 / 1024:>10.2f} {pct:>11.1f}%")
        print("  " + "-" * 49)
        print(f"  {'TOTAL (peak)':<25} {total / 1024 / 1024:>10.2f} {'100.0':>11}%")


def measure_weight_memory(model: nn.Module) -> Tuple[int, int]:
    """Measure memory consumed by model parameters and buffers.

    WHY separate parameters from buffers?
    - Parameters are the learned weights (can be quantized).
    - Buffers are things like causal masks, position indices (usually small,
      but they still consume memory).
    """
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return param_bytes, buffer_bytes


def estimate_kv_cache_memory(
    config: SmallGPTConfig,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = 4,
) -> int:
    """Estimate KV cache memory for a given sequence length.

    WHY estimate instead of measure?  Because the KV cache size is deterministic
    given the model config and sequence length.  We can compute it analytically:

        KV cache = 2 * n_layers * batch * seq_len * n_heads * head_dim * dtype_bytes
                   ^                                ^
                   K and V tensors                   one per layer

    This formula is universal across ALL transformer architectures.
    On edge devices, this is often the memory BOTTLENECK for long sequences.
    """
    kv_per_layer = 2 * batch_size * seq_len * config.n_heads * config.head_dim * dtype_bytes
    total_kv = kv_per_layer * config.n_layers
    return total_kv


def measure_activation_memory(
    model: nn.Module,
    input_ids: torch.Tensor,
) -> int:
    """Measure peak activation memory during a forward pass.

    WHY use gc.collect() before measuring?  Because Python's garbage collector
    may not have freed previous tensors yet.  We want a clean baseline.

    Note: On CPU, torch doesn't have a built-in memory allocator tracker like
    CUDA's torch.cuda.max_memory_allocated().  So we use a profiler-based
    approach to measure allocations.
    """
    gc.collect()

    # Use the torch profiler to track memory allocations during forward pass.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
    ) as prof:
        with torch.no_grad():
            _ = model(input_ids)

    # Sum up all positive memory allocations (ignoring frees).
    # WHY sum positives only?  Because we want PEAK memory, which is the
    # maximum amount of memory that was ever allocated simultaneously.
    # The profiler records allocs and frees; peak is the max prefix sum.
    total_alloc = 0
    peak_alloc = 0
    for event in prof.key_averages():
        alloc = event.cpu_memory_usage
        if alloc > 0:
            total_alloc += alloc
            peak_alloc = max(peak_alloc, total_alloc)

    return peak_alloc


# ---------------------------------------------------------------------------
# Memory timeline across prefill and decode phases
# ---------------------------------------------------------------------------

@dataclass
class MemoryTimelineEntry:
    """One entry in the memory timeline."""
    phase: str           # "prefill" or "decode"
    step: int            # token position (for decode) or 0 (for prefill)
    seq_len: int         # current sequence length
    kv_cache_bytes: int  # estimated KV cache size
    total_estimated_bytes: int  # weights + activations + KV cache


def build_memory_timeline(
    config: SmallGPTConfig,
    prefill_len: int,
    decode_steps: int,
    weight_bytes: int,
    activation_bytes: int,
    batch_size: int = 1,
) -> List[MemoryTimelineEntry]:
    """Build a memory timeline across prefill and decode phases.

    WHY model this as a timeline?  Because memory usage is NOT constant during
    inference.  It changes dramatically between phases:

      Prefill phase:
        - Process all input tokens at once.
        - Activations are large (proportional to seq_len).
        - KV cache is populated for the entire input.

      Decode phase:
        - Generate one token at a time.
        - Activations are small (seq_len=1 per step).
        - KV cache GROWS by one position per step.

    On edge devices, you might fit the prefill phase but OOM during decode
    if the KV cache grows too large.  This timeline reveals that risk.
    """
    timeline: List[MemoryTimelineEntry] = []

    # Prefill: process all input tokens at once.
    kv_prefill = estimate_kv_cache_memory(config, prefill_len, batch_size)
    timeline.append(MemoryTimelineEntry(
        phase="prefill",
        step=0,
        seq_len=prefill_len,
        kv_cache_bytes=kv_prefill,
        total_estimated_bytes=weight_bytes + activation_bytes + kv_prefill,
    ))

    # Decode: generate one token at a time, KV cache grows.
    for step in range(1, decode_steps + 1):
        current_seq_len = prefill_len + step
        kv_decode = estimate_kv_cache_memory(config, current_seq_len, batch_size)
        # Activation memory during decode is small (processing 1 token),
        # but we conservatively use the same estimate as prefill.
        # A more precise estimate would be much smaller.
        decode_activation = activation_bytes // prefill_len  # rough per-token estimate
        timeline.append(MemoryTimelineEntry(
            phase="decode",
            step=step,
            seq_len=current_seq_len,
            kv_cache_bytes=kv_decode,
            total_estimated_bytes=weight_bytes + decode_activation + kv_decode,
        ))

    return timeline


def print_memory_timeline(
    timeline: List[MemoryTimelineEntry],
    device_memory_gb: float = 4.0,
) -> None:
    """Print memory timeline with visual bar chart.

    WHY include a device memory limit?  Because the whole point is to answer
    "do we fit?"  Without a target, the numbers are meaningless.  A Snapdragon
    device might allocate 4 GB for AI; we need to see if we stay under that.
    """
    device_memory_bytes = device_memory_gb * 1024 * 1024 * 1024

    print(f"\n  Memory Timeline (device budget: {device_memory_gb:.1f} GB)")
    print(f"  {'Phase':<8} {'Step':>4} {'SeqLen':>7} {'KV Cache':>10} {'Total':>10} {'Budget%':>8}  Bar")
    print("  " + "-" * 70)

    for entry in timeline:
        pct = entry.total_estimated_bytes / device_memory_bytes * 100
        bar_len = int(pct / 2)  # scale: 2% per character
        bar = "#" * min(bar_len, 50)
        over = " OVER!" if pct > 100 else ""
        print(
            f"  {entry.phase:<8} {entry.step:>4} {entry.seq_len:>7} "
            f"{entry.kv_cache_bytes / 1024 / 1024:>9.2f}M "
            f"{entry.total_estimated_bytes / 1024 / 1024:>9.2f}M "
            f"{pct:>7.1f}%  |{bar}{over}"
        )

    peak = max(timeline, key=lambda e: e.total_estimated_bytes)
    print(f"\n  Peak memory: {peak.total_estimated_bytes / 1024 / 1024:.2f} MB "
          f"at {peak.phase} step {peak.step} (seq_len={peak.seq_len})")
    if peak.total_estimated_bytes > device_memory_bytes:
        print(f"  WARNING: Peak exceeds device budget by "
              f"{(peak.total_estimated_bytes - device_memory_bytes) / 1024 / 1024:.1f} MB!")
    else:
        headroom = device_memory_bytes - peak.total_estimated_bytes
        print(f"  Headroom: {headroom / 1024 / 1024:.1f} MB remaining")


# ---------------------------------------------------------------------------
# Scaling analysis: what happens with bigger models?
# ---------------------------------------------------------------------------

@dataclass
class ScalingScenario:
    """A model scaling scenario for memory projection.

    WHY project to larger models?  Because our small profiling model is
    4 layers / 256 hidden.  Real edge models are 7B-13B parameters.
    We need to know if our optimization strategy (quantization, KV cache
    compression) will be sufficient at production scale.
    """
    name: str
    n_layers: int
    hidden_dim: int
    n_heads: int
    vocab_size: int = 32000  # LLaMA-style vocab
    seq_len: int = 2048
    dtype_bytes: int = 2     # FP16 for edge deployment


def project_memory_at_scale(scenario: ScalingScenario) -> Dict[str, float]:
    """Project memory usage for a larger model scenario.

    WHY analytical estimation?  Because we can't run a 7B model on a laptop
    for profiling.  But the memory formulas are well-defined:

      Weight memory = total_params * dtype_bytes
      KV cache = 2 * n_layers * seq_len * hidden_dim * dtype_bytes
      Activations ~ batch * seq_len * hidden_dim * n_layers * ~10 (intermediate tensors)
    """
    head_dim = scenario.hidden_dim // scenario.n_heads

    # Weight estimation for a transformer:
    # - Embedding: vocab_size * hidden_dim
    # - Per layer: 4 * hidden_dim^2 (QKV + out) + 8 * hidden_dim^2 (FFN up/down)
    #   = 12 * hidden_dim^2 per layer (approximately)
    # - Final LN + head: negligible vs above
    embedding_params = scenario.vocab_size * scenario.hidden_dim
    per_layer_params = 12 * scenario.hidden_dim ** 2  # approximate
    total_params = embedding_params + per_layer_params * scenario.n_layers
    weight_bytes = total_params * scenario.dtype_bytes

    # KV cache
    kv_bytes = (2 * scenario.n_layers * scenario.seq_len *
                scenario.n_heads * head_dim * scenario.dtype_bytes)

    # Activation estimate (rough: ~10 intermediate tensors per layer)
    act_bytes = (scenario.seq_len * scenario.hidden_dim *
                 scenario.n_layers * 10 * scenario.dtype_bytes)

    total = weight_bytes + kv_bytes + act_bytes

    return {
        "name": scenario.name,
        "total_params": total_params,
        "weight_mb": weight_bytes / 1024 / 1024,
        "kv_cache_mb": kv_bytes / 1024 / 1024,
        "activation_mb": act_bytes / 1024 / 1024,
        "total_mb": total / 1024 / 1024,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("  SCRIPT 02: Memory Profiling for Edge AI Inference")
    print("  Tracking peak memory, allocation breakdown, and scaling projections.")
    print("=" * 80)

    # --- Step 1: Build model and measure weight memory ---
    config = SmallGPTConfig()
    model = SmallGPT(config)
    model.eval()

    weight_bytes, buffer_bytes = measure_weight_memory(model)
    print(f"\n  [Weights] Model parameters:  {weight_bytes / 1024 / 1024:.2f} MB")
    print(f"  [Weights] Buffers (masks):   {buffer_bytes / 1024 / 1024:.4f} MB")

    # --- Step 2: Measure activation memory during prefill ---
    # WHY seq_len=128?  It's a typical edge inference prompt length.
    # Longer prompts will use more activation memory.
    seq_len = 128
    batch_size = 1
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    print(f"\n  [Activations] Measuring peak activation memory for seq_len={seq_len}...")
    activation_bytes = measure_activation_memory(model, input_ids)
    print(f"  [Activations] Peak allocation: {activation_bytes / 1024 / 1024:.2f} MB")

    # --- Step 3: Estimate KV cache ---
    kv_bytes = estimate_kv_cache_memory(config, seq_len, batch_size)
    print(f"\n  [KV Cache] Estimated for seq_len={seq_len}: {kv_bytes / 1024 / 1024:.4f} MB")

    # --- Step 4: Full memory breakdown ---
    breakdown = MemoryBreakdown(
        weights_bytes=weight_bytes,
        buffers_bytes=buffer_bytes,
        activation_peak_bytes=activation_bytes,
        kv_cache_bytes=kv_bytes,
        total_peak_bytes=weight_bytes + buffer_bytes + activation_bytes + kv_bytes,
    )

    print("\n" + "=" * 80)
    print("  MEMORY BREAKDOWN (SmallGPT, seq_len=128, FP32)")
    print("=" * 80)
    breakdown.print_report()

    # --- Step 5: Memory timeline across prefill + decode ---
    print("\n" + "=" * 80)
    print("  MEMORY TIMELINE: Prefill (128 tokens) + Decode (64 tokens)")
    print("=" * 80)

    timeline = build_memory_timeline(
        config=config,
        prefill_len=128,
        decode_steps=64,
        weight_bytes=weight_bytes,
        activation_bytes=activation_bytes,
        batch_size=1,
    )
    # WHY 4.0 GB budget?  This is a realistic estimate for an AI workload
    # on a Snapdragon-class device with 12-16 GB total LPDDR.
    print_memory_timeline(timeline, device_memory_gb=4.0)

    # --- Step 6: KV cache scaling with sequence length ---
    # WHY is this important?  Because KV cache grows LINEARLY with seq_len.
    # For long-context models (32K, 128K tokens), KV cache can dwarf the
    # model weights.  On edge devices, this is often the binding constraint.
    print("\n" + "=" * 80)
    print("  KV CACHE SCALING WITH SEQUENCE LENGTH")
    print("=" * 80)
    print(f"\n  {'Seq Len':>8} {'KV Cache (MB)':>14} {'% of Weights':>14}")
    print("  " + "-" * 38)
    for sl in [64, 128, 256, 512, 1024, 2048, 4096]:
        kv = estimate_kv_cache_memory(config, sl)
        pct = kv / weight_bytes * 100
        print(f"  {sl:>8} {kv / 1024 / 1024:>14.2f} {pct:>13.1f}%")

    print("\n  NOTE: At seq_len=4096, KV cache is a significant fraction of weight memory.")
    print("  For production models (7B+ params), KV cache at long context can EXCEED weights.")

    # --- Step 7: Scaling projections to real-world models ---
    print("\n" + "=" * 80)
    print("  SCALING PROJECTIONS: Real-World Edge Models (FP16)")
    print("=" * 80)
    print(f"\n  On edge devices with 12-16 GB shared LPDDR, we might have 4-6 GB")
    print(f"  available for AI.  This profile tells us if we even fit.")

    scenarios = [
        ScalingScenario("TinyLLaMA-1.1B", n_layers=22, hidden_dim=2048, n_heads=32, seq_len=2048),
        ScalingScenario("Phi-2 (2.7B)", n_layers=32, hidden_dim=2560, n_heads=32, seq_len=2048),
        ScalingScenario("LLaMA-7B", n_layers=32, hidden_dim=4096, n_heads=32, seq_len=2048),
        ScalingScenario("LLaMA-7B-4K", n_layers=32, hidden_dim=4096, n_heads=32, seq_len=4096),
        ScalingScenario("LLaMA-13B", n_layers=40, hidden_dim=5120, n_heads=40, seq_len=2048),
    ]

    print(f"\n  {'Model':<20} {'Params':>10} {'Weights':>10} {'KV Cache':>10} {'Activations':>12} {'Total':>10} {'Fits 6GB?':>10}")
    print("  " + "-" * 84)
    for s in scenarios:
        proj = project_memory_at_scale(s)
        fits = "YES" if proj["total_mb"] < 6144 else "NO"
        print(
            f"  {proj['name']:<20} "
            f"{proj['total_params'] / 1e9:>9.1f}B "
            f"{proj['weight_mb']:>9.0f}M "
            f"{proj['kv_cache_mb']:>9.0f}M "
            f"{proj['activation_mb']:>11.0f}M "
            f"{proj['total_mb']:>9.0f}M "
            f"{fits:>10}"
        )

    # --- Key takeaways ---
    print("\n" + "=" * 80)
    print("  KEY TAKEAWAYS")
    print("=" * 80)
    print("""
  1. WEIGHT MEMORY dominates for small models, but KV CACHE dominates for
     long-context inference.  On edge, both matter.

  2. A 7B FP16 model needs ~14 GB for weights alone -- it doesn't fit in a
     6 GB AI budget.  You MUST quantize (INT4 = ~3.5 GB).

  3. KV cache at seq_len=4096 adds another ~1 GB for a 7B model (FP16).
     Quantizing KV cache to INT8 halves this.

  4. ACTIVATION memory is ephemeral but peaks during prefill (when you
     process the full prompt at once).  For edge, keep batch_size=1.

  5. The memory timeline shows that peak memory occurs at the END of decode
     (when KV cache is largest).  Plan for this, not for prefill peak.

  TRAINIUM PARALLEL:  On Trainium, I profiled HBM usage to discover that
  activation memory during large-batch training was the bottleneck.  The
  solution was activation checkpointing + tensor parallelism.  On edge,
  the solution is quantization + KV cache compression.  Different tools,
  same diagnostic methodology.
    """)


if __name__ == "__main__":
    main()
