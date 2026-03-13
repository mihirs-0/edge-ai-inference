"""
Latency Decomposition Profiler
===============================
Template for decomposing LLM inference into stages
and identifying whether each stage is compute-bound or memory-bound.

This is the diagnostic tool described in Memo 1.
On real hardware, you'd replace the synthetic model with the actual
deployment target and use hardware-specific profiling APIs.
"""

import torch
import torch.nn as nn
import time
import json
import numpy as np
from dataclasses import dataclass, field, asdict


@dataclass
class StageProfile:
    name: str
    latency_ms: float
    memory_read_mb: float       # estimated bytes read from memory
    memory_write_mb: float      # estimated bytes written
    flops: float                # floating point operations
    arithmetic_intensity: float  # FLOPs / bytes_moved
    bound: str                  # "compute" or "memory"


@dataclass
class InferenceProfile:
    model_name: str
    seq_length: int
    batch_size: int
    dtype: str
    stages: list = field(default_factory=list)
    total_latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    peak_memory_mb: float = 0.0

    def add_stage(self, stage: StageProfile):
        self.stages.append(stage)

    def summary(self):
        print(f"\n{'='*70}")
        print(f"  Inference Profile: {self.model_name}")
        print(f"  seq_length={self.seq_length}, batch_size={self.batch_size}, dtype={self.dtype}")
        print(f"{'='*70}")
        print(f"  {'Stage':<20} {'Latency':>10} {'Arith.Int.':>12} {'Bound':>10} {'% Total':>10}")
        print(f"  {'─'*62}")

        total = sum(s.latency_ms for s in self.stages)
        for s in self.stages:
            pct = (s.latency_ms / total * 100) if total > 0 else 0
            print(f"  {s.name:<20} {s.latency_ms:>8.2f}ms {s.arithmetic_intensity:>10.1f} "
                  f"{s.bound:>10} {pct:>8.1f}%")

        print(f"  {'─'*62}")
        print(f"  {'Total':<20} {total:>8.2f}ms")
        if self.tokens_per_second > 0:
            print(f"  Throughput: {self.tokens_per_second:.1f} tokens/sec")
        print(f"  Peak memory: {self.peak_memory_mb:.0f} MB")
        print()


def estimate_prefill_profile(
    num_layers: int,
    hidden_dim: int,
    num_heads: int,
    head_dim: int,
    seq_length: int,
    batch_size: int,
    bandwidth_gb_s: float,
    compute_tops: float,
    dtype_bytes: int = 1,  # INT8
) -> StageProfile:
    """
    Estimate prefill stage characteristics.

    Prefill processes all input tokens in parallel.
    Dominated by matrix multiplications: QKV projections + attention + FFN.
    Typically compute-bound for reasonable sequence lengths.
    """
    # Approximate FLOPs for one transformer layer (prefill)
    # QKV projection: 3 * 2 * batch * seq * hidden^2
    # Attention: 2 * batch * heads * seq^2 * head_dim
    # FFN: 2 * 2 * batch * seq * hidden * 4*hidden (assuming 4x expansion)
    qkv_flops = 3 * 2 * batch_size * seq_length * hidden_dim * hidden_dim
    attn_flops = 2 * batch_size * num_heads * seq_length * seq_length * head_dim
    ffn_flops = 2 * 2 * batch_size * seq_length * hidden_dim * (4 * hidden_dim)
    total_flops = num_layers * (qkv_flops + attn_flops + ffn_flops)

    # Memory reads: weights + input activations
    weight_bytes_per_layer = (3 * hidden_dim * hidden_dim + 2 * hidden_dim * 4 * hidden_dim) * dtype_bytes
    total_read_bytes = num_layers * (weight_bytes_per_layer + batch_size * seq_length * hidden_dim * dtype_bytes)
    total_read_mb = total_read_bytes / (1024**2)

    # Arithmetic intensity
    total_bytes_moved = total_read_bytes * 2  # approximate read + write
    ai = total_flops / total_bytes_moved if total_bytes_moved > 0 else 0

    # Latency estimate: max of compute time and memory time
    compute_time_ms = total_flops / (compute_tops * 1e12) * 1000
    memory_time_ms = total_bytes_moved / (bandwidth_gb_s * 1e9) * 1000
    latency_ms = max(compute_time_ms, memory_time_ms)
    bound = "compute" if compute_time_ms >= memory_time_ms else "memory"

    return StageProfile(
        name="prefill",
        latency_ms=latency_ms,
        memory_read_mb=total_read_mb,
        memory_write_mb=total_read_mb * 0.3,  # rough estimate
        flops=total_flops,
        arithmetic_intensity=ai,
        bound=bound
    )


def estimate_decode_profile(
    num_layers: int,
    hidden_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_length: int,
    batch_size: int,
    bandwidth_gb_s: float,
    compute_tops: float,
    dtype_bytes: int = 1,
) -> StageProfile:
    """
    Estimate decode stage characteristics (per token).

    Decode generates one token at a time.
    Each step reads all weights + entire KV-cache.
    Typically memory-bound because arithmetic intensity is very low.
    """
    # FLOPs per decode step (single token, but attends to full sequence)
    qkv_flops = 3 * 2 * batch_size * 1 * hidden_dim * hidden_dim
    attn_flops = 2 * batch_size * num_heads * 1 * seq_length * head_dim
    ffn_flops = 2 * 2 * batch_size * 1 * hidden_dim * (4 * hidden_dim)
    total_flops = num_layers * (qkv_flops + attn_flops + ffn_flops)

    # Memory: must read all weights + KV-cache for full sequence
    weight_bytes_per_layer = (3 * hidden_dim * hidden_dim + 2 * hidden_dim * 4 * hidden_dim) * dtype_bytes
    kv_bytes_per_layer = 2 * num_kv_heads * head_dim * seq_length * dtype_bytes * batch_size
    total_read_bytes = num_layers * (weight_bytes_per_layer + kv_bytes_per_layer)
    total_read_mb = total_read_bytes / (1024**2)

    total_bytes_moved = total_read_bytes * 1.3  # read-dominated
    ai = total_flops / total_bytes_moved if total_bytes_moved > 0 else 0

    compute_time_ms = total_flops / (compute_tops * 1e12) * 1000
    memory_time_ms = total_bytes_moved / (bandwidth_gb_s * 1e9) * 1000
    latency_ms = max(compute_time_ms, memory_time_ms)
    bound = "compute" if compute_time_ms >= memory_time_ms else "memory"

    return StageProfile(
        name=f"decode (per token)",
        latency_ms=latency_ms,
        memory_read_mb=total_read_mb,
        memory_write_mb=total_read_mb * 0.1,
        flops=total_flops,
        arithmetic_intensity=ai,
        bound=bound
    )


def profile_model_on_device(
    model_name: str,
    num_layers: int, hidden_dim: int, num_heads: int, num_kv_heads: int, head_dim: int,
    seq_length: int, batch_size: int,
    bandwidth_gb_s: float, compute_tops: float,
    weight_dtype_bytes: int = 1,
    num_output_tokens: int = 128
) -> InferenceProfile:
    """Full inference profile: prefill + N decode steps."""

    profile = InferenceProfile(
        model_name=model_name,
        seq_length=seq_length,
        batch_size=batch_size,
        dtype="int8" if weight_dtype_bytes == 1 else "fp16"
    )

    # Prefill
    prefill = estimate_prefill_profile(
        num_layers, hidden_dim, num_heads, head_dim,
        seq_length, batch_size, bandwidth_gb_s, compute_tops, weight_dtype_bytes
    )
    profile.add_stage(prefill)

    # Decode (averaged over growing context)
    avg_ctx = seq_length + num_output_tokens // 2
    decode = estimate_decode_profile(
        num_layers, hidden_dim, num_heads, num_kv_heads, head_dim,
        avg_ctx, batch_size, bandwidth_gb_s, compute_tops, weight_dtype_bytes
    )
    decode.name = f"decode (avg over {num_output_tokens} tokens)"
    decode.latency_ms *= num_output_tokens  # total decode time
    profile.add_stage(decode)

    total = prefill.latency_ms + decode.latency_ms
    profile.total_latency_ms = total
    profile.tokens_per_second = num_output_tokens / (decode.latency_ms / 1000) if decode.latency_ms > 0 else 0

    return profile


if __name__ == "__main__":
    print("="*70)
    print("  LATENCY DECOMPOSITION PROFILER")
    print("  Where does inference time actually go?")
    print("="*70)

    # Llama-3.2-3B on Snapdragon 8 Elite
    profile = profile_model_on_device(
        model_name="Llama-3.2-3B (INT8) on Snapdragon 8 Elite",
        num_layers=28, hidden_dim=3072, num_heads=24, num_kv_heads=8, head_dim=128,
        seq_length=512, batch_size=1,
        bandwidth_gb_s=77.0, compute_tops=45.0,
        weight_dtype_bytes=1, num_output_tokens=128
    )
    profile.summary()

    # Same model, longer context — watch decode blow up
    profile_long = profile_model_on_device(
        model_name="Llama-3.2-3B (INT8) on Snapdragon 8 Elite [long context]",
        num_layers=28, hidden_dim=3072, num_heads=24, num_kv_heads=8, head_dim=128,
        seq_length=4096, batch_size=1,
        bandwidth_gb_s=77.0, compute_tops=45.0,
        weight_dtype_bytes=1, num_output_tokens=128
    )
    profile_long.summary()

    # Show the crossover: sweep sequence length
    print("="*70)
    print("  SEQUENCE LENGTH SWEEP: Finding the Memory-Bound Crossover")
    print("="*70)
    print(f"\n  {'Seq Length':>10} {'Prefill Bound':>15} {'Decode Bound':>15} {'Decode ms/tok':>15}")
    print(f"  {'─'*55}")

    for seq_len in [128, 256, 512, 1024, 2048, 4096, 8192]:
        prefill = estimate_prefill_profile(
            28, 3072, 24, 128, seq_len, 1, 77.0, 45.0
        )
        decode = estimate_decode_profile(
            28, 3072, 24, 8, 128, seq_len, 1, 77.0, 45.0
        )
        print(f"  {seq_len:>10} {prefill.bound:>15} {decode.bound:>15} {decode.latency_ms:>13.2f}")
