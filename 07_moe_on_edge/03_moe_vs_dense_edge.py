#!/usr/bin/env python3
"""
03_moe_vs_dense_edge.py
=======================
Compare a dense model vs an MoE model on edge: quality proxy, throughput,
and peak memory.  Build a decision matrix for when to use each.

WHY THIS FILE EXISTS
--------------------
The natural question after scripts 01 and 02 is: "Should I even bother with
MoE on edge, or should I just use a dense model?"

The answer depends on a three-way tradeoff:
  1. MEMORY: Dense models use 100% of their params per token.  MoE models
     store all experts but only use top-k.  If you're memory-limited (not
     compute-limited), the dense model that FITS wins over the MoE that
     DOESN'T FIT.

  2. QUALITY: MoE models have more total parameters and thus more capacity.
     A 14B MoE with 3.5B active can potentially match a 7B dense model in
     quality while using half the FLOPs.  But only if it fits in memory.

  3. LATENCY: Dense models have predictable latency (one path through the
     network).  MoE models have variable latency (routing + expert loading).
     With offloading, MoE latency can balloon unpredictably.

Patterson's insight applies directly:
    "On edge, if you're memory-limited (not compute-limited), a dense model
     that fits in memory might beat an MoE that doesn't."

This script quantifies all three dimensions so you can make an informed choice.

MAPPING TO QUALCOMM EDGE INFERENCE
-----------------------------------
On Snapdragon, the Hexagon NPU is optimized for dense, regular compute patterns.
MoE's conditional computation (routing, sparse expert selection) may not map
efficiently to the NPU's fixed-function units.  Dense models, by contrast,
are bread-and-butter for NPU optimization via QNN.
"""

from __future__ import annotations

import time
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------------------------------------------------------------
# "On edge, if you're memory-limited (not compute-limited), a dense model
# that fits in memory might beat an MoE that doesn't."
#
# This is counterintuitive: more parameters = better model, right?  Not when
# you can't fit them.  And not when loading them costs more than computing
# with them.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Model Configurations
# ---------------------------------------------------------------------------

@dataclass
class DenseConfig:
    """Configuration for a dense transformer model.

    WHY dense for comparison?  Because dense models are the baseline for
    edge deployment.  They have predictable memory usage, predictable latency,
    and well-understood NPU mappings.  MoE must beat this baseline to be worth
    the added complexity.
    """
    name: str
    hidden_dim: int
    ffn_dim: int
    num_layers: int
    num_heads: int
    vocab_size: int = 32000
    total_params_b: float = 0.0     # Will be computed
    bytes_per_param: float = 0.5    # INT4 default

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @property
    def memory_gb(self) -> float:
        """Weight memory in GB at configured precision."""
        return self.total_params_b * 1e9 * self.bytes_per_param / (1024**3)

    @property
    def flops_per_token(self) -> float:
        """Approximate FLOPs per token (forward pass only).

        WHY approximate?  Because exact FLOP counting requires tracking every
        op.  The dominant cost is 2 * params (each param participates in one
        multiply and one add per token).  This is accurate to within ~10%
        for transformer models.
        """
        return 2 * self.total_params_b * 1e9


@dataclass
class MoEEdgeConfig:
    """Configuration for an MoE model, for comparison with dense.

    WHY separate from script 01's MoEConfig?  Because here we need to
    track FLOPs and quality proxies, not just memory.  Different struct
    for a different purpose.
    """
    name: str
    hidden_dim: int
    ffn_dim: int
    num_layers: int
    num_heads: int
    num_experts: int
    top_k: int
    vocab_size: int = 32000
    total_params_b: float = 0.0
    active_params_b: float = 0.0
    bytes_per_param: float = 0.5

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @property
    def memory_gb(self) -> float:
        """Weight memory for ALL experts (total footprint)."""
        return self.total_params_b * 1e9 * self.bytes_per_param / (1024**3)

    @property
    def active_memory_gb(self) -> float:
        """Weight memory for active parameters only (shared + top-k experts)."""
        return self.active_params_b * 1e9 * self.bytes_per_param / (1024**3)

    @property
    def flops_per_token(self) -> float:
        """FLOPs per token using only ACTIVE parameters."""
        return 2 * self.active_params_b * 1e9

    @property
    def activation_ratio(self) -> float:
        return self.active_params_b / self.total_params_b


# ---------------------------------------------------------------------------
# Actual PyTorch Models (small scale, for real benchmarking)
# ---------------------------------------------------------------------------

class DenseFFN(nn.Module):
    """Standard dense feed-forward network."""
    def __init__(self, hidden_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.up = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEFFN(nn.Module):
    """MoE feed-forward network with top-k routing.

    WHY build both models with the same sub-components?  So the comparison
    is fair.  The only difference is MoE has multiple FFN copies and a
    routing layer; the dense model has one (larger) FFN.
    """
    def __init__(self, hidden_dim: int, ffn_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            DenseFFN(hidden_dim, ffn_dim) for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Route
        logits = self.router(x)
        weights, indices = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)

        # Compute (token-level routing)
        # WHY token-level and not batch-level?  Because real MoE routers
        # make per-token decisions.  Different tokens in the same batch
        # can go to different experts.
        batch_size = x.shape[0]
        output = torch.zeros_like(x)
        for b in range(batch_size):
            for k in range(self.top_k):
                eid = indices[b, k].item()
                output[b] += weights[b, k] * self.experts[int(eid)](x[b:b+1]).squeeze(0)
        return output


class DenseTransformerBlock(nn.Module):
    """Dense transformer block."""
    def __init__(self, hidden_dim: int, ffn_dim: int, num_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        # Simplified attention (no causal mask for this benchmark)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.ffn = DenseFFN(hidden_dim, ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        residual = x
        x = self.ln1(x)
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, T, C)
        x = self.out_proj(x) + residual

        # FFN
        x = x + self.ffn(self.ln2(x))
        return x


class MoETransformerBlock(nn.Module):
    """MoE transformer block (same attention, MoE FFN)."""
    def __init__(self, hidden_dim: int, ffn_dim: int, num_heads: int,
                 num_experts: int, top_k: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # MoE FFN instead of dense FFN
        self.ffn = MoEFFN(hidden_dim, ffn_dim, num_experts, top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ln1(x)
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, T, C)
        x = self.out_proj(x) + residual

        x = x + self.ffn(self.ln2(x))
        return x


class BenchmarkModel(nn.Module):
    """Generic benchmark model that can be either dense or MoE.

    WHY a unified class?  So we can swap between dense and MoE with a single
    flag and ensure the benchmarking harness treats both identically.  No
    "apples to oranges" comparison issues.
    """
    def __init__(self, hidden_dim: int, ffn_dim: int, num_layers: int,
                 num_heads: int, is_moe: bool = False,
                 num_experts: int = 1, top_k: int = 1) -> None:
        super().__init__()
        self.is_moe = is_moe
        if is_moe:
            self.blocks = nn.ModuleList([
                MoETransformerBlock(hidden_dim, ffn_dim, num_heads, num_experts, top_k)
                for _ in range(num_layers)
            ])
        else:
            self.blocks = nn.ModuleList([
                DenseTransformerBlock(hidden_dim, ffn_dim, num_heads)
                for _ in range(num_layers)
            ])
        self.output_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    """Structured benchmark result for comparison.

    WHY track reconstruction_error?  It's a proxy for model quality.  We can't
    run real NLP benchmarks on randomly-initialized models, but we CAN measure
    how well the model reconstructs a target signal.  More parameters (and thus
    more capacity) should give lower reconstruction error.  This lets us see
    the quality-per-param advantage of MoE.
    """
    model_type: str               # "Dense" or "MoE"
    model_name: str
    total_params: int
    active_params: int            # Same as total for dense
    memory_gb: float              # Total weight memory
    active_memory_gb: float       # Active weight memory
    avg_latency_ms: float         # Average forward pass latency
    throughput_tokens_per_sec: float
    reconstruction_error: float   # Proxy for quality
    flops_per_token: float
    quality_per_flop: float       # 1/error * 1/flops (higher = better)
    quality_per_byte: float       # 1/error * 1/memory (higher = better)


def benchmark_model(
    model: nn.Module,
    model_type: str,
    model_name: str,
    total_params_b: float,
    active_params_b: float,
    memory_gb: float,
    active_memory_gb: float,
    hidden_dim: int,
    seq_len: int = 64,
    num_warmup: int = 5,
    num_runs: int = 20,
) -> BenchmarkResult:
    """Run benchmarks on a model: latency, throughput, and quality proxy.

    WHY reconstruction error as quality proxy?  We create a synthetic target
    (a known signal), run it through the model, and measure how well the output
    preserves the signal structure.  This is NOT a real quality metric, but it
    correlates with model capacity: more parameters = more expressive = lower
    reconstruction error.  It's a fair proxy for comparing architectures.
    """
    model.eval()

    # --- Quality proxy: reconstruction error ---
    # Create a structured synthetic signal (not random noise)
    # WHY structured?  Because random noise tests nothing -- any linear transform
    # can "fit" random noise equally well.  A structured signal (sinusoidal
    # patterns at different frequencies) tests whether the model preserves
    # complex structure, which correlates with real-world quality.
    torch.manual_seed(42)
    t = torch.linspace(0, 2 * math.pi, seq_len).unsqueeze(0).unsqueeze(-1)
    frequencies = torch.linspace(0.5, 5.0, hidden_dim).unsqueeze(0).unsqueeze(0)
    target_signal = torch.sin(t * frequencies)  # (1, seq_len, hidden_dim)

    with torch.no_grad():
        output = model(target_signal)
        # Measure how well the model preserves the signal structure
        # WHY use cosine similarity?  Because we care about directional
        # alignment, not magnitude.  A model that scales the output but
        # preserves the pattern structure is still "good."
        cos_sim = F.cosine_similarity(
            output.flatten().unsqueeze(0),
            target_signal.flatten().unsqueeze(0)
        ).item()
        # Convert to "error" (lower is better)
        reconstruction_error = 1.0 - abs(cos_sim)

    # --- Latency benchmark ---
    # Warmup
    x = torch.randn(1, seq_len, hidden_dim)
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(x)

    # Timed runs
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x)
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_latency = np.mean(latencies)
    throughput = (seq_len / avg_latency) * 1000  # tokens/sec

    # Compute efficiency metrics
    flops = 2 * active_params_b * 1e9
    # Quality per FLOP: how much quality do you get per unit of compute?
    # WHY this metric?  Because if MoE gives 10% better quality at the same
    # FLOPs, that's a win.  But if it gives 10% better quality at 2x the
    # memory cost, that might NOT be a win on edge.
    quality_per_flop = (1.0 / max(reconstruction_error, 1e-6)) / flops * 1e9
    quality_per_byte = (1.0 / max(reconstruction_error, 1e-6)) / max(memory_gb, 0.001)

    return BenchmarkResult(
        model_type=model_type,
        model_name=model_name,
        total_params=int(total_params_b * 1e9),
        active_params=int(active_params_b * 1e9),
        memory_gb=memory_gb,
        active_memory_gb=active_memory_gb,
        avg_latency_ms=avg_latency,
        throughput_tokens_per_sec=throughput,
        reconstruction_error=reconstruction_error,
        flops_per_token=flops,
        quality_per_flop=quality_per_flop,
        quality_per_byte=quality_per_byte,
    )


# ---------------------------------------------------------------------------
# Comparison Experiments
# ---------------------------------------------------------------------------

def experiment_head_to_head() -> List[BenchmarkResult]:
    """Compare dense vs MoE models at similar compute budgets.

    WHY control for compute?  Because the fair comparison is: given the same
    number of FLOPs per token, does MoE give better quality?  And what's the
    memory penalty?

    Comparison pairs:
    1. Dense 7B vs MoE 14B (7B active = same compute, MoE has 2x memory)
    2. Dense 3B vs MoE 6B (3B active = same compute, MoE has 2x memory)
    3. Dense 1B vs MoE 2B (1B active = same compute, MoE has 2x memory)

    At small scale, we build actual PyTorch models and benchmark them.
    At large scale, we project analytically.
    """
    print("\n" + "=" * 90)
    print("  EXPERIMENT 1: Dense vs MoE Head-to-Head")
    print("  Controlling for compute (FLOPs per token), comparing quality and memory")
    print("=" * 90)

    results: List[BenchmarkResult] = []

    # --- Small-scale actual PyTorch comparison ---
    # These are tiny models we can actually run
    comparisons = [
        {
            "label": "Pair A: ~equal FLOPs, MoE has 4x experts",
            "dense": {"hidden": 256, "ffn": 512, "layers": 4, "heads": 4},
            "moe": {"hidden": 256, "ffn": 256, "layers": 4, "heads": 4,
                     "experts": 4, "top_k": 1},
        },
        {
            "label": "Pair B: ~equal FLOPs, MoE has 8x experts",
            "dense": {"hidden": 256, "ffn": 512, "layers": 4, "heads": 4},
            "moe": {"hidden": 256, "ffn": 256, "layers": 4, "heads": 4,
                     "experts": 8, "top_k": 1},
        },
        {
            "label": "Pair C: larger models, top-2 routing",
            "dense": {"hidden": 384, "ffn": 768, "layers": 6, "heads": 6},
            "moe": {"hidden": 384, "ffn": 384, "layers": 6, "heads": 6,
                     "experts": 8, "top_k": 2},
        },
    ]

    for comp in comparisons:
        print(f"\n  --- {comp['label']} ---")

        # Build dense model
        d = comp["dense"]
        dense_model = BenchmarkModel(
            d["hidden"], d["ffn"], d["layers"], d["heads"],
            is_moe=False,
        )
        dense_params = dense_model.total_params()
        dense_params_b = dense_params / 1e9
        dense_mem = dense_params * 0.5 / (1024**3)  # INT4

        dense_result = benchmark_model(
            dense_model, "Dense", f"Dense-{d['hidden']}d-{d['layers']}L",
            dense_params_b, dense_params_b,
            dense_mem, dense_mem,
            d["hidden"],
        )
        results.append(dense_result)

        # Build MoE model
        m = comp["moe"]
        moe_model = BenchmarkModel(
            m["hidden"], m["ffn"], m["layers"], m["heads"],
            is_moe=True, num_experts=m["experts"], top_k=m["top_k"],
        )
        moe_total_params = moe_model.total_params()
        moe_total_b = moe_total_params / 1e9
        # Active params = shared (attention, LN) + top_k expert FFNs
        # Approximate: total - (experts-top_k)/experts * expert_ffn_params
        moe_expert_ffn_params = sum(
            p.numel() for p in moe_model.blocks[0].ffn.experts[0].parameters()
        )
        moe_shared_params = moe_total_params - (moe_expert_ffn_params * m["experts"] * m["layers"])
        moe_active_params = moe_shared_params + (moe_expert_ffn_params * m["top_k"] * m["layers"])
        moe_active_b = moe_active_params / 1e9
        moe_mem = moe_total_params * 0.5 / (1024**3)
        moe_active_mem = moe_active_params * 0.5 / (1024**3)

        moe_result = benchmark_model(
            moe_model, "MoE",
            f"MoE-{m['hidden']}d-{m['layers']}L-{m['experts']}x-top{m['top_k']}",
            moe_total_b, moe_active_b,
            moe_mem, moe_active_mem,
            m["hidden"],
        )
        results.append(moe_result)

        # Print comparison
        print(f"\n  {'Metric':<30} {'Dense':>15} {'MoE':>15} {'MoE Advantage':>15}")
        print("  " + "-" * 77)
        print(f"  {'Total Params':.<30} {dense_result.total_params:>15,} {moe_result.total_params:>15,} "
              f"{moe_result.total_params/dense_result.total_params:>14.1f}x")
        print(f"  {'Active Params':.<30} {dense_result.active_params:>15,} {moe_result.active_params:>15,} "
              f"{moe_result.active_params/dense_result.active_params:>14.1f}x")
        print(f"  {'Memory (GB, INT4)':.<30} {dense_result.memory_gb:>15.4f} {moe_result.memory_gb:>15.4f} "
              f"{moe_result.memory_gb/max(dense_result.memory_gb,1e-6):>14.1f}x")
        print(f"  {'Avg Latency (ms)':.<30} {dense_result.avg_latency_ms:>15.2f} {moe_result.avg_latency_ms:>15.2f} "
              f"{moe_result.avg_latency_ms/dense_result.avg_latency_ms:>14.1f}x")
        print(f"  {'Recon Error (lower=better)':.<30} {dense_result.reconstruction_error:>15.4f} "
              f"{moe_result.reconstruction_error:>15.4f} "
              f"{'BETTER' if moe_result.reconstruction_error < dense_result.reconstruction_error else 'WORSE':>15}")
        print(f"  {'Quality/FLOP':.<30} {dense_result.quality_per_flop:>15.2f} "
              f"{moe_result.quality_per_flop:>15.2f} "
              f"{'BETTER' if moe_result.quality_per_flop > dense_result.quality_per_flop else 'WORSE':>15}")
        print(f"  {'Quality/Byte':.<30} {dense_result.quality_per_byte:>15.2f} "
              f"{moe_result.quality_per_byte:>15.2f} "
              f"{'BETTER' if moe_result.quality_per_byte > dense_result.quality_per_byte else 'WORSE':>15}")

    return results


def experiment_analytical_comparison() -> None:
    """Analytical comparison of real-world model sizes on edge devices.

    WHY analytical?  Because we can't fit a 7B model in a Python script's
    memory.  But we CAN compute the exact memory, FLOPs, and throughput
    analytically, which is actually more informative than running a toy model.
    """
    print("\n" + "=" * 90)
    print("  EXPERIMENT 2: Analytical Comparison at Real-World Scale")
    print("=" * 90)

    dense_configs = [
        DenseConfig("Dense 1.5B", 2048, 5504, 16, 16, total_params_b=1.5),
        DenseConfig("Dense 3B", 2560, 6912, 24, 20, total_params_b=3.0),
        DenseConfig("Dense 7B", 4096, 11008, 32, 32, total_params_b=7.0),
    ]

    moe_configs = [
        MoEEdgeConfig("MoE 4x0.5B", 1024, 2816, 12, 8, 4, 1,
                       total_params_b=2.0, active_params_b=0.75),
        MoEEdgeConfig("MoE 8x1.5B", 2048, 5504, 16, 16, 8, 2,
                       total_params_b=12.0, active_params_b=3.25),
        MoEEdgeConfig("MoE 8x3B", 2560, 6912, 24, 20, 8, 2,
                       total_params_b=24.0, active_params_b=6.5),
        MoEEdgeConfig("Mixtral 8x7B", 4096, 14336, 32, 32, 8, 2,
                       total_params_b=46.7, active_params_b=12.9),
    ]

    # Device specs
    device_usable_gb = 6.0  # Snapdragon 8 Gen 3 usable DRAM
    npu_tops = 45.0         # Snapdragon 8 Gen 3 Hexagon NPU (INT8)
    flash_bw_gbps = 1.8     # UFS 4.0

    print(f"\n  Device: Snapdragon 8 Gen 3")
    print(f"  Usable DRAM: {device_usable_gb} GB")
    print(f"  NPU: {npu_tops} TOPS (INT8)")
    print(f"  Flash: {flash_bw_gbps} GB/s\n")

    all_models = []

    # Analyze dense models
    print(f"  --- Dense Models (INT4) ---")
    print(f"  {'Model':<20} {'Params':>8} {'Memory':>8} {'FLOPs/tok':>12} "
          f"{'Throughput':>12} {'Fits?':>6}")
    print("  " + "-" * 68)

    for cfg in dense_configs:
        mem = cfg.memory_gb
        fits = mem < device_usable_gb
        # Throughput estimate: NPU TOPS / FLOPs per token
        # WHY divide TOPS by FLOPs?  Because TOPS tells us how many operations
        # per second the NPU can do.  FLOPs per token tells us how many
        # operations one token needs.  The ratio is tokens per second.
        flops = cfg.flops_per_token
        throughput_tok_s = (npu_tops * 1e12) / flops if flops > 0 else 0
        print(f"  {cfg.name:<20} {cfg.total_params_b:>7.1f}B {mem:>7.1f}G "
              f"{flops/1e9:>10.1f}G {throughput_tok_s:>10.0f} t/s "
              f"{'YES' if fits else 'NO':>6}")
        all_models.append({
            "name": cfg.name, "type": "Dense", "params": cfg.total_params_b,
            "active": cfg.total_params_b, "memory": mem, "fits": fits,
            "throughput": throughput_tok_s, "flops": flops,
        })

    # Analyze MoE models
    print(f"\n  --- MoE Models (INT4) ---")
    print(f"  {'Model':<20} {'Total':>8} {'Active':>8} {'Memory':>8} "
          f"{'FLOPs/tok':>12} {'Throughput':>12} {'Fits?':>6}")
    print("  " + "-" * 76)

    for cfg in moe_configs:
        mem = cfg.memory_gb
        fits = mem < device_usable_gb
        flops = cfg.flops_per_token
        throughput_tok_s = (npu_tops * 1e12) / flops if flops > 0 else 0
        print(f"  {cfg.name:<20} {cfg.total_params_b:>7.1f}B {cfg.active_params_b:>7.1f}B "
              f"{mem:>7.1f}G {flops/1e9:>10.1f}G {throughput_tok_s:>10.0f} t/s "
              f"{'YES' if fits else 'NO':>6}")
        all_models.append({
            "name": cfg.name, "type": "MoE", "params": cfg.total_params_b,
            "active": cfg.active_params_b, "memory": mem, "fits": fits,
            "throughput": throughput_tok_s, "flops": flops,
        })

    # --- Key comparisons ---
    print(f"\n  --- Key Matchups ---")

    # Dense 3B vs MoE 8x1.5B (similar active params)
    print(f"\n  Dense 3B vs MoE 8x1.5B (similar active FLOPs):")
    print(f"    Dense 3B:     3.0B active, {3.0 * 0.5 / 1.0:.1f} GB memory, FITS in DRAM")
    print(f"    MoE 8x1.5B: 3.25B active, {12.0 * 0.5 / 1.0:.1f} GB memory, DOES NOT FIT")
    print(f"    Verdict: Dense 3B wins on edge because it FITS.")
    print(f"    MoE has ~8% more active params but needs 4x the memory.")

    # Dense 7B vs MoE 8x3B (MoE has same active params but 3x memory)
    print(f"\n  Dense 7B vs MoE 8x3B (MoE matches active compute):")
    print(f"    Dense 7B:    7.0B active, {7.0 * 0.5 / 1.0:.1f} GB memory, barely fits")
    print(f"    MoE 8x3B:   6.5B active, {24.0 * 0.5 / 1.0:.1f} GB memory, WAY too large")
    print(f"    Verdict: Dense 7B is borderline but feasible; MoE is impossible.")

    return all_models


def build_decision_matrix() -> None:
    """Build a decision matrix: when to use dense vs MoE on edge.

    WHY a matrix?  Because the "dense vs MoE" decision depends on multiple
    factors simultaneously.  A matrix makes the decision process systematic
    instead of ad-hoc.
    """
    print("\n" + "=" * 90)
    print("  DECISION MATRIX: Dense vs MoE on Edge Devices")
    print("=" * 90)

    @dataclass
    class Scenario:
        """A deployment scenario with constraints."""
        name: str
        available_memory_gb: float
        required_quality: str          # "low", "medium", "high"
        latency_budget_ms: float       # Per-token latency budget
        has_fast_flash: bool           # UFS 4.0+ available?
        recommendation: str
        reasoning: str

    scenarios = [
        Scenario(
            "Flagship phone, chat assistant",
            6.0, "high", 50.0, True,
            "Dense 3-7B (INT4)",
            "Need low latency + high quality. Dense 3B fits easily; 7B is tight.\n"
            "    MoE would need offloading, adding unpredictable latency spikes."
        ),
        Scenario(
            "Mid-range phone, text completion",
            4.0, "medium", 100.0, True,
            "Dense 1.5-3B (INT4)",
            "4 GB usable means only small models fit. Dense 1.5B is comfortable.\n"
            "    MoE 4x0.5B (1B total INT4) could work but adds complexity for minimal gain."
        ),
        Scenario(
            "Budget phone, simple tasks",
            2.5, "low", 200.0, False,
            "Dense 0.5-1B (INT4)",
            "Very tight memory. eMMC storage makes offloading impractical.\n"
            "    Dense is the only viable option. Keep it small and fast."
        ),
        Scenario(
            "Edge IoT device, batch processing",
            12.0, "high", 500.0, True,
            "MoE 8x1.5B (INT4) or Dense 7B",
            "12 GB usable is enough for MoE 8x1.5B (~6GB INT4) WITH room for KV cache.\n"
            "    Higher latency budget means offloading overhead is tolerable.\n"
            "    MoE wins here: more capacity than Dense 7B at similar compute."
        ),
        Scenario(
            "Always-on assistant, streaming",
            6.0, "medium", 30.0, True,
            "Dense 1.5-3B (INT4)",
            "30ms per-token budget is TIGHT. No room for offloading jitter.\n"
            "    Dense model with NPU acceleration is the only way to hit this SLA."
        ),
        Scenario(
            "Offline document analysis",
            8.0, "high", 2000.0, True,
            "MoE with expert offloading",
            "2-second latency budget is generous. Expert offloading is viable.\n"
            "    MoE can deliver higher quality per FLOP.\n"
            "    Expert caching amortizes I/O over the document."
        ),
    ]

    for scenario in scenarios:
        print(f"\n  SCENARIO: {scenario.name}")
        print(f"    Memory: {scenario.available_memory_gb} GB | "
              f"Quality: {scenario.required_quality} | "
              f"Latency: {scenario.latency_budget_ms} ms/token | "
              f"Fast flash: {'Yes' if scenario.has_fast_flash else 'No'}")
        print(f"    RECOMMENDATION: {scenario.recommendation}")
        print(f"    WHY: {scenario.reasoning}")

    # Summary rules
    print(f"\n  {'='*90}")
    print(f"  DECISION RULES (in order of priority)")
    print(f"  {'='*90}")
    print("""
  1. IF available_memory < 3 GB:
       USE Dense (small).  No room for MoE's extra expert parameters.

  2. IF latency_budget < 50 ms/token:
       USE Dense.  MoE routing + potential offloading adds jitter that
       can blow past tight latency SLAs.

  3. IF available_memory > 8 GB AND latency_budget > 200 ms:
       CONSIDER MoE.  Enough memory to fit a meaningful MoE, and enough
       latency headroom for offloading overhead.

  4. IF has_fast_flash AND latency_budget > 500 ms:
       MoE with expert offloading is viable.  Expert caching makes it
       practical for document-level tasks.

  5. DEFAULT:
       USE Dense.  It's simpler, more predictable, and better optimized
       on NPU hardware (QNN, Core ML, etc.).

  BOTTOM LINE:  MoE wins on edge ONLY when you have surplus memory and
  relaxed latency requirements.  For the typical phone deployment (tight
  memory, tight latency), dense models are almost always the right choice.
    """)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_comparison(results: List[BenchmarkResult]) -> None:
    """Visualize the dense vs MoE comparison."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available, skipping visualization.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Separate dense and MoE results
    dense_results = [r for r in results if r.model_type == "Dense"]
    moe_results = [r for r in results if r.model_type == "MoE"]

    # --- Panel 1: Memory vs Active Params ---
    ax1 = axes[0, 0]
    for r in dense_results:
        ax1.scatter(r.total_params / 1e6, r.memory_gb * 1024,
                    c='#3498db', s=100, zorder=5, label='Dense' if r == dense_results[0] else '')
        ax1.annotate(r.model_name, (r.total_params / 1e6, r.memory_gb * 1024),
                     fontsize=7, ha='left', va='bottom')
    for r in moe_results:
        ax1.scatter(r.total_params / 1e6, r.memory_gb * 1024,
                    c='#e74c3c', s=100, marker='D', zorder=5,
                    label='MoE (total)' if r == moe_results[0] else '')
        ax1.scatter(r.active_params / 1e6, r.active_memory_gb * 1024,
                    c='#e74c3c', s=60, marker='o', alpha=0.5, zorder=5,
                    label='MoE (active)' if r == moe_results[0] else '')
        ax1.annotate(r.model_name, (r.total_params / 1e6, r.memory_gb * 1024),
                     fontsize=7, ha='left', va='bottom')

    ax1.set_xlabel("Parameters (millions)")
    ax1.set_ylabel("Memory (MB, INT4)")
    ax1.set_title("Memory Footprint: Dense vs MoE")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # --- Panel 2: Latency comparison ---
    ax2 = axes[0, 1]
    names = [r.model_name for r in results]
    latencies = [r.avg_latency_ms for r in results]
    colors = ['#3498db' if r.model_type == 'Dense' else '#e74c3c' for r in results]
    bars = ax2.barh(range(len(results)), latencies, color=colors, alpha=0.8)
    ax2.set_yticks(range(len(results)))
    ax2.set_yticklabels(names, fontsize=7)
    ax2.set_xlabel("Avg Latency (ms)")
    ax2.set_title("Inference Latency (without offloading)")
    ax2.grid(axis='x', alpha=0.3)
    # Add legend
    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color='#3498db', label='Dense'),
                        Patch(color='#e74c3c', label='MoE')], fontsize=8)

    # --- Panel 3: Quality per FLOP ---
    ax3 = axes[1, 0]
    for r in dense_results:
        ax3.scatter(r.flops_per_token / 1e6, r.reconstruction_error,
                    c='#3498db', s=100, zorder=5, label='Dense' if r == dense_results[0] else '')
    for r in moe_results:
        ax3.scatter(r.flops_per_token / 1e6, r.reconstruction_error,
                    c='#e74c3c', s=100, marker='D', zorder=5,
                    label='MoE' if r == moe_results[0] else '')
    ax3.set_xlabel("FLOPs per Token (millions)")
    ax3.set_ylabel("Reconstruction Error (lower = better)")
    ax3.set_title("Quality per FLOP: MoE Advantage?")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    # --- Panel 4: The tradeoff space ---
    ax4 = axes[1, 1]
    for r in results:
        color = '#3498db' if r.model_type == 'Dense' else '#e74c3c'
        marker = 'o' if r.model_type == 'Dense' else 'D'
        size = 80 + r.total_params / 1e4  # Size proportional to params
        ax4.scatter(r.memory_gb * 1024, r.quality_per_flop,
                    c=color, s=size, marker=marker, alpha=0.7, zorder=5)
        ax4.annotate(r.model_name, (r.memory_gb * 1024, r.quality_per_flop),
                     fontsize=6, ha='center', va='bottom')

    # Add device memory limit
    ax4.axvline(x=6.0 * 1024, color='red', linestyle='--', alpha=0.5,
                label='6 GB DRAM limit')
    ax4.set_xlabel("Memory (MB, INT4)")
    ax4.set_ylabel("Quality per FLOP (higher = better)")
    ax4.set_title("The Edge Tradeoff: Quality vs Memory")
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/Users/mihir/edge-ai-inference/07_moe_on_edge/03_moe_vs_dense.png",
                dpi=150, bbox_inches='tight')
    print("\n  [SAVED] Comparison chart -> 07_moe_on_edge/03_moe_vs_dense.png")
    plt.close()


def plot_decision_landscape() -> None:
    """Visualize the decision landscape: memory vs latency budget with regions."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("  [SKIP] matplotlib not available, skipping visualization.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # Define regions
    # WHY these boundaries?  They come from the analysis above:
    # - < 3 GB: only small dense models
    # - 3-8 GB: dense preferred (MoE needs offloading)
    # - > 8 GB: MoE becomes viable
    # Latency boundaries:
    # - < 50 ms: real-time, dense only
    # - 50-200 ms: interactive, dense preferred
    # - > 200 ms: batch, MoE viable

    # Fill regions
    # Dense only (tight memory OR tight latency)
    ax.fill_between([0, 3], [0, 0], [2000, 2000], alpha=0.15, color='blue',
                     label='Dense Only (memory-constrained)')
    ax.fill_between([0, 16], [0, 0], [50, 50], alpha=0.15, color='cyan',
                     label='Dense Only (latency-constrained)')

    # Dense preferred
    ax.fill_between([3, 8], [50, 50], [200, 200], alpha=0.15, color='green',
                     label='Dense Preferred')

    # MoE viable
    ax.fill_between([8, 16], [200, 200], [2000, 2000], alpha=0.15, color='red',
                     label='MoE Viable')

    # MoE with offloading
    ax.fill_between([3, 8], [200, 200], [2000, 2000], alpha=0.15, color='orange',
                     label='MoE w/ Offloading (if fast flash)')

    # Plot scenario points
    scenarios = [
        (6.0, 50, "Flagship\nchat"),
        (4.0, 100, "Mid-range\ncompletion"),
        (2.5, 200, "Budget\nphone"),
        (12.0, 500, "Edge IoT\nbatch"),
        (6.0, 30, "Always-on\nassistant"),
        (8.0, 2000, "Offline\nanalysis"),
    ]

    for mem, lat, label in scenarios:
        ax.scatter(mem, lat, c='black', s=80, zorder=10)
        ax.annotate(label, (mem, lat), fontsize=7, ha='center', va='bottom',
                     xytext=(0, 10), textcoords='offset points')

    ax.set_xlabel("Available DRAM (GB)", fontsize=12)
    ax.set_ylabel("Latency Budget (ms/token)", fontsize=12)
    ax.set_title("Dense vs MoE Decision Landscape", fontsize=14)
    ax.set_yscale('log')
    ax.set_xlim(0, 16)
    ax.set_ylim(10, 3000)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/Users/mihir/edge-ai-inference/07_moe_on_edge/03_decision_landscape.png",
                dpi=150, bbox_inches='tight')
    print("  [SAVED] Decision landscape -> 07_moe_on_edge/03_decision_landscape.png")
    plt.close()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main comparison workflow.

    This script answers: "Given my edge device constraints, should I deploy
    a dense model or an MoE model?"  The answer is almost always "dense,"
    unless you have generous memory and relaxed latency requirements.
    """
    print("=" * 90)
    print("  SCRIPT 03: Dense vs MoE on Edge -- The Full Comparison")
    print("  \"On edge, if you're memory-limited, a dense model that fits might beat")
    print("   an MoE that doesn't.\"")
    print("=" * 90)

    # --- Experiment 1: Head-to-head benchmarks ---
    results = experiment_head_to_head()

    # --- Experiment 2: Analytical comparison at real scale ---
    experiment_analytical_comparison()

    # --- Decision matrix ---
    build_decision_matrix()

    # --- Visualizations ---
    plot_comparison(results)
    plot_decision_landscape()

    # --- Final verdict ---
    print("\n" + "=" * 90)
    print("  FINAL VERDICT")
    print("=" * 90)
    print("""
  FOR MOST EDGE DEPLOYMENTS, DENSE MODELS WIN.

  Why?
  1. MEMORY EFFICIENCY: Dense models use 100% of stored parameters per token.
     MoE models waste 50-75% of their memory on inactive experts.

  2. PREDICTABLE LATENCY: Dense models have deterministic latency (same path
     every token).  MoE has variable latency (different experts, potential
     offloading delays).  SLAs need worst-case, not average-case.

  3. NPU OPTIMIZATION: Qualcomm QNN, Apple Core ML, and Android NNAPI are
     all optimized for dense, regular compute patterns.  MoE's conditional
     execution may fall back to CPU, losing the NPU advantage.

  4. SIMPLER DEPLOYMENT: Dense models have one set of weights to manage.
     MoE requires expert management, caching strategies, and offloading
     infrastructure.

  WHEN MoE WINS ON EDGE:
  - 12+ GB devices with relaxed latency (edge servers, IoT hubs)
  - Batch processing where expert caching amortizes I/O
  - Specialized domains where expert specialization matters more than latency
  - Future devices with UFS 5.0+ and larger DRAM budgets

  BOTTOM LINE: Dense for phones.  MoE for edge servers.
    """)


if __name__ == "__main__":
    main()
