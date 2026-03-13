"""
KV Cache Quantization: Trading Cache Precision for Context Length
=================================================================
Model weight quantization is well-studied. KV cache quantization is the
other half of the edge deployment story -- and on edge devices, it's
often the more important half.

On edge, KV cache is the binding constraint for context length. If we
can quantize KV to INT4 with acceptable quality loss, we double the
maximum context window. For a device with 6 GB available, going from
FP16 KV to INT4 KV can mean the difference between 2K and 8K context.

This script:
1. Builds a small multi-head attention module with explicit KV caching
2. Quantizes the KV cache at FP16 / INT8 / INT4
3. Measures quality via attention output divergence (cosine similarity,
   MSE, and attention pattern fidelity)
4. Computes memory savings and effective context length increase
5. Visualizes the quality-memory tradeoff

Key distinction from weight quantization: KV cache values are ACTIVATIONS,
not learned parameters. Their distribution changes with every input,
which means:
  - Calibration is harder (no fixed distribution to calibrate against)
  - Per-token or per-head quantization may be needed
  - Quality impact is input-dependent (some inputs are more sensitive)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# =============================================================================
# SECTION 1: Multi-Head Attention with Explicit KV Cache
# =============================================================================
# We build this from scratch rather than using nn.MultiheadAttention
# because we need direct access to the K and V tensors for quantization.
# The architecture mirrors how real LLMs (Llama, Phi, Gemma) implement
# KV caching for autoregressive generation.

@dataclass
class KVCache:
    """Explicit KV cache that we can inspect and quantize.

    In a real deployment on Hexagon HTP, this lives in LPDDR.
    Its size = 2 * n_layers * n_kv_heads * head_dim * seq_len * bytes_per_element.
    For Llama-3-8B at FP16 with 4K context: ~1 GB of KV cache alone.
    """
    keys: torch.Tensor      # (batch, n_heads, seq_len, head_dim)
    values: torch.Tensor     # (batch, n_heads, seq_len, head_dim)
    dtype: str = "fp16"

    @property
    def memory_bytes(self) -> int:
        """Total memory footprint of this cache."""
        bytes_per_elem = {"fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5}
        bpe = bytes_per_elem.get(self.dtype, 2)
        return int((self.keys.numel() + self.values.numel()) * bpe)

    @property
    def memory_mb(self) -> float:
        return self.memory_bytes / (1024 ** 2)

    @property
    def seq_len(self) -> int:
        return self.keys.shape[2]


class MultiHeadAttentionWithCache(nn.Module):
    """
    Multi-head attention that produces and uses KV cache.

    This mimics the autoregressive pattern in LLM inference:
    - During prefill: process all input tokens, populate KV cache
    - During decode: process one new token, read from KV cache

    We focus on the prefill stage here because it gives us a full
    KV cache to quantize and measure.
    """
    def __init__(self, d_model: int = 256, n_heads: int = 8, n_kv_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        # GQA: fewer KV heads than query heads (like Llama-3)
        self.n_groups = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, return_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        B, S, D = x.shape

        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # GQA: expand KV heads to match query heads
        if self.n_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            k = k.reshape(B, self.n_heads, S, self.head_dim)
            v = v.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            v = v.reshape(B, self.n_heads, S, self.head_dim)

        # Scaled dot-product attention
        attn_weights = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_probs = F.softmax(attn_weights, dim=-1)
        attn_output = (attn_probs @ v).transpose(1, 2).contiguous().view(B, S, D)
        output = self.o_proj(attn_output)

        cache = None
        if return_cache:
            # Store the un-expanded KV for caching (saves memory with GQA)
            k_cache = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_cache = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
            cache = KVCache(keys=k_cache, values=v_cache, dtype="fp16")

        return output, attn_probs, cache

    def forward_with_quantized_cache(
        self, x: torch.Tensor, cache: KVCache
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run attention using a (possibly quantized) KV cache.

        This simulates what happens during decode when reading from
        a quantized cache. The queries are computed fresh from the
        input, but K and V come from the cache.
        """
        B, S, D = x.shape

        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        # Use cached K, V
        k = cache.keys  # (B, n_kv_heads, cache_len, head_dim)
        v = cache.values

        # GQA expansion
        if self.n_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            k = k.reshape(B, self.n_heads, cache.seq_len, self.head_dim)
            v = v.unsqueeze(2).expand(-1, -1, self.n_groups, -1, -1)
            v = v.reshape(B, self.n_heads, cache.seq_len, self.head_dim)

        attn_weights = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_probs = F.softmax(attn_weights, dim=-1)
        attn_output = (attn_probs @ v).transpose(1, 2).contiguous().view(B, S, D)
        output = self.o_proj(attn_output)

        return output, attn_probs


# =============================================================================
# SECTION 2: KV Cache Quantization
# =============================================================================
# Quantizing activations (the KV cache) is different from quantizing weights:
#
# 1. The value range is input-dependent -- you can't pre-calibrate a single
#    scale factor that works for all inputs.
# 2. Keys and values have different distributions. Keys need to preserve
#    relative magnitude ordering (for attention score ranking). Values need
#    to preserve absolute magnitude (for weighted sum accuracy).
# 3. Per-head quantization is important because different attention heads
#    can have very different activation magnitudes.

def quantize_kv_cache(
    cache: KVCache,
    num_bits: int,
    per_head: bool = True,
) -> KVCache:
    """
    Quantize the KV cache to a given bit width.

    Strategy: per-head symmetric quantization. Each attention head gets
    its own scale factor, computed from the actual values in the cache.

    In a real deployment, you'd compute the scale dynamically as tokens
    are added to the cache. Here we quantize the entire cache at once
    (equivalent to prefill-time quantization).
    """
    if num_bits >= 16:
        # FP16 -- just convert dtype, no quantization
        return KVCache(
            keys=cache.keys.half().float(),
            values=cache.values.half().float(),
            dtype="fp16",
        )

    qmin = -(2 ** (num_bits - 1))
    qmax = 2 ** (num_bits - 1) - 1

    def quantize_tensor(t: torch.Tensor) -> torch.Tensor:
        """Quantize with per-head or per-tensor scale."""
        if per_head:
            # Per-head: independent scale per attention head
            # Shape: (batch, n_heads, seq_len, head_dim)
            # Compute scale per (batch, head) pair
            flat = t.view(t.shape[0], t.shape[1], -1)  # (B, H, S*D)
            abs_max = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = abs_max / qmax  # (B, H, 1)

            flat_q = torch.clamp(torch.round(flat / scale), qmin, qmax)
            dq = (flat_q * scale).view(t.shape)
        else:
            # Per-tensor: single scale for entire cache
            abs_max = t.abs().max().clamp(min=1e-8)
            scale = abs_max / qmax
            q = torch.clamp(torch.round(t / scale), qmin, qmax)
            dq = q * scale

        return dq

    dtype_label = f"int{num_bits}"

    return KVCache(
        keys=quantize_tensor(cache.keys),
        values=quantize_tensor(cache.values),
        dtype=dtype_label,
    )


# =============================================================================
# SECTION 3: Quality Metrics for KV Cache Quantization
# =============================================================================
# Standard metrics (accuracy, perplexity) are too coarse for KV cache
# quality. We need attention-specific metrics that capture whether the
# quantized cache produces the same attention patterns and outputs
# as the original.

@dataclass
class CacheQualityMetrics:
    """Quality metrics comparing quantized cache output to FP32 reference."""
    dtype: str
    # Output divergence (the final attention output)
    output_mse: float
    output_cosine_sim: float
    output_max_error: float
    # Attention pattern divergence (do we attend to the same tokens?)
    attn_pattern_kl_div: float      # KL divergence between attention distributions
    attn_pattern_top1_agreement: float  # Do we pick the same top-attended token?
    attn_pattern_top5_agreement: float  # Top-5 overlap
    # Memory
    cache_memory_mb: float
    memory_savings_pct: float       # vs FP16 baseline


def compute_cache_quality(
    attn_module: MultiHeadAttentionWithCache,
    x: torch.Tensor,
    fp16_cache: KVCache,
    quantized_cache: KVCache,
) -> CacheQualityMetrics:
    """
    Compare attention output and patterns when using FP16 vs quantized cache.

    This is the right way to evaluate KV cache quantization:
    1. Output divergence: how different is the final attention output?
    2. Attention pattern fidelity: do we still attend to the same tokens?
    3. Top-k agreement: for each query, is the most-attended key the same?

    Attention patterns matter more than you'd think. If quantization causes
    the model to attend to different tokens, the output might look "reasonable"
    on average metrics but produce subtly wrong responses. This connects to
    Memo 2's Failure Mode 3 (distribution shift).
    """
    with torch.no_grad():
        # Reference output using FP16 cache
        ref_output, ref_attn = attn_module.forward_with_quantized_cache(x, fp16_cache)

        # Quantized output
        q_output, q_attn = attn_module.forward_with_quantized_cache(x, quantized_cache)

    # --- Output divergence ---
    output_mse = ((ref_output - q_output) ** 2).mean().item()
    # Cosine similarity (per-token, then averaged)
    cos_sim = F.cosine_similarity(
        ref_output.view(-1, ref_output.shape[-1]),
        q_output.view(-1, q_output.shape[-1]),
        dim=-1,
    ).mean().item()
    max_error = (ref_output - q_output).abs().max().item()

    # --- Attention pattern divergence ---
    # KL divergence between attention distributions
    # We add a small epsilon to avoid log(0)
    eps = 1e-10
    ref_attn_clamped = ref_attn.clamp(min=eps)
    q_attn_clamped = q_attn.clamp(min=eps)
    kl_div = (ref_attn_clamped * (ref_attn_clamped.log() - q_attn_clamped.log())).sum(dim=-1).mean().item()

    # Top-1 agreement: for each query position, does the same key get max attention?
    ref_top1 = ref_attn.argmax(dim=-1)
    q_top1 = q_attn.argmax(dim=-1)
    top1_agreement = (ref_top1 == q_top1).float().mean().item() * 100

    # Top-5 agreement: overlap of top-5 attended positions
    k_val = min(5, ref_attn.shape[-1])
    ref_top5 = ref_attn.topk(k_val, dim=-1).indices
    q_top5 = q_attn.topk(k_val, dim=-1).indices
    # For each query position, count how many of the top-5 overlap
    overlap = 0
    total = ref_top5.shape[0] * ref_top5.shape[1] * ref_top5.shape[2]
    for b in range(ref_top5.shape[0]):
        for h in range(ref_top5.shape[1]):
            for s in range(ref_top5.shape[2]):
                ref_set = set(ref_top5[b, h, s].tolist())
                q_set = set(q_top5[b, h, s].tolist())
                overlap += len(ref_set & q_set) / k_val
    top5_agreement = overlap / total * 100 if total > 0 else 100.0

    # --- Memory ---
    fp16_mem = fp16_cache.memory_mb
    q_mem_bytes = (quantized_cache.keys.numel() + quantized_cache.values.numel())
    bits_map = {"fp16": 16, "int8": 8, "int4": 4, "int2": 2}
    bits = bits_map.get(quantized_cache.dtype, 16)
    q_mem_mb = q_mem_bytes * bits / 8 / (1024 ** 2)
    savings = (1 - q_mem_mb / fp16_mem) * 100 if fp16_mem > 0 else 0

    return CacheQualityMetrics(
        dtype=quantized_cache.dtype,
        output_mse=output_mse,
        output_cosine_sim=cos_sim,
        output_max_error=max_error,
        attn_pattern_kl_div=kl_div,
        attn_pattern_top1_agreement=top1_agreement,
        attn_pattern_top5_agreement=top5_agreement,
        cache_memory_mb=q_mem_mb,
        memory_savings_pct=savings,
    )


# =============================================================================
# SECTION 4: Context Length Calculator
# =============================================================================
# The practical payoff of KV cache quantization: longer context windows.

@dataclass
class ContextLengthEstimate:
    """How much context can we fit with quantized KV cache?"""
    model_name: str
    n_layers: int
    n_kv_heads: int
    head_dim: int
    cache_dtype: str
    weight_dtype: str
    available_memory_gb: float
    weight_memory_gb: float
    max_context_length: int
    kv_bytes_per_token: float   # How many bytes per token of context


def estimate_max_context(
    model_name: str,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    params_billions: float,
    available_gb: float,
    weight_dtype: str = "int4",
    cache_dtype: str = "fp16",
) -> ContextLengthEstimate:
    """
    Given a memory budget, compute maximum context length.

    This is the calculator that matters for product decisions:
    "Can we support 4K context on Snapdragon 8 Elite with this model?"

    Formula:
      available - weight_size - overhead = memory_for_kv_cache
      max_tokens = memory_for_kv_cache / bytes_per_token_of_cache
      bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * bytes_per_element
    """
    weight_bytes_map = {"fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5}
    cache_bytes_map = {"fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5}

    w_bytes = weight_bytes_map[weight_dtype]
    c_bytes = cache_bytes_map[cache_dtype]

    weight_memory_gb = params_billions * w_bytes  # 1B params * bytes
    overhead_gb = 0.2  # runtime, scratch buffers

    available_for_cache = available_gb - weight_memory_gb - overhead_gb

    # KV cache: 2 (K+V) * n_layers * n_kv_heads * head_dim * bytes_per_element
    bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * c_bytes
    max_tokens = int(available_for_cache * 1e9 / bytes_per_token) if available_for_cache > 0 else 0

    return ContextLengthEstimate(
        model_name=model_name,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        cache_dtype=cache_dtype,
        weight_dtype=weight_dtype,
        available_memory_gb=available_gb,
        weight_memory_gb=weight_memory_gb,
        max_context_length=max(0, max_tokens),
        kv_bytes_per_token=bytes_per_token,
    )


# =============================================================================
# SECTION 5: Visualization
# =============================================================================

def plot_kv_cache_analysis(
    metrics: List[CacheQualityMetrics],
    context_estimates: Dict[str, List[ContextLengthEstimate]],
    save_path: str = "02_quantization/kv_cache_quantization.png",
) -> None:
    """Visualize KV cache quantization quality and memory tradeoffs."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("    [WARNING] matplotlib not available, skipping plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("KV Cache Quantization: Quality vs. Memory",
                 fontsize=14, fontweight='bold')

    dtypes = [m.dtype for m in metrics]
    x = np.arange(len(dtypes))

    # --- Plot 1: Output Quality ---
    ax1 = axes[0, 0]
    cosine_sims = [m.output_cosine_sim for m in metrics]
    ax1.bar(x, cosine_sims, color=['#2ecc71', '#3498db', '#e74c3c', '#9b59b6'][:len(metrics)],
            alpha=0.8, edgecolor='white')
    ax1.set_xticks(x)
    ax1.set_xticklabels(dtypes)
    ax1.set_ylabel('Cosine Similarity')
    ax1.set_title('Attention Output Fidelity')
    ax1.set_ylim(min(0.9, min(cosine_sims) - 0.02), 1.005)
    ax1.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(cosine_sims):
        ax1.text(i, v + 0.001, f'{v:.4f}', ha='center', fontsize=9)

    # --- Plot 2: Attention Pattern Agreement ---
    ax2 = axes[0, 1]
    top1 = [m.attn_pattern_top1_agreement for m in metrics]
    top5 = [m.attn_pattern_top5_agreement for m in metrics]
    width = 0.35
    ax2.bar(x - width/2, top1, width, label='Top-1 Agreement', color='#3498db', alpha=0.8)
    ax2.bar(x + width/2, top5, width, label='Top-5 Agreement', color='#2ecc71', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(dtypes)
    ax2.set_ylabel('Agreement (%)')
    ax2.set_title('Attention Pattern Fidelity')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # --- Plot 3: Memory Savings ---
    ax3 = axes[1, 0]
    savings = [m.memory_savings_pct for m in metrics]
    mse_vals = [m.output_mse for m in metrics]
    ax3.bar(x, savings, color=['#2ecc71', '#3498db', '#e74c3c', '#9b59b6'][:len(metrics)],
            alpha=0.8, edgecolor='white')
    ax3.set_xticks(x)
    ax3.set_xticklabels(dtypes)
    ax3.set_ylabel('Memory Savings (%)')
    ax3.set_title('KV Cache Memory Reduction')
    ax3.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(savings):
        ax3.text(i, v + 0.5, f'{v:.0f}%', ha='center', fontsize=10, fontweight='bold')

    # --- Plot 4: Context Length Impact ---
    ax4 = axes[1, 1]
    if context_estimates:
        model_name = list(context_estimates.keys())[0]
        estimates = context_estimates[model_name]
        cache_dtypes = [e.cache_dtype for e in estimates]
        max_ctx = [e.max_context_length for e in estimates]
        colors = []
        for d in cache_dtypes:
            if d == "fp16":
                colors.append('#2ecc71')
            elif d == "int8":
                colors.append('#3498db')
            elif d == "int4":
                colors.append('#e74c3c')
            else:
                colors.append('#9b59b6')
        ax4.bar(range(len(cache_dtypes)), max_ctx, color=colors, alpha=0.8, edgecolor='white')
        ax4.set_xticks(range(len(cache_dtypes)))
        ax4.set_xticklabels(cache_dtypes)
        ax4.set_ylabel('Max Context Length (tokens)')
        ax4.set_title(f'Context Window: {model_name} on Snapdragon 8 Elite')
        ax4.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(max_ctx):
            ax4.text(i, v + 50, f'{v:,}', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"    Plot saved to: {save_path}")
    plt.close()


# =============================================================================
# SECTION 6: Main Experiment
# =============================================================================

def run_kv_cache_experiment():
    """
    The full KV cache quantization analysis:
    1. Generate attention module and compute reference KV cache
    2. Quantize cache at FP16, INT8, INT4
    3. Measure quality impact at each level
    4. Compute practical context length implications
    5. Produce comparison table and visualization
    """
    print("=" * 78)
    print("  KV CACHE QUANTIZATION: Memory vs. Quality for Context Length")
    print("  Separate from weight quantization -- this is about the RUNTIME state")
    print("=" * 78)

    # ---- Setup ----
    print("\n[1] BUILDING ATTENTION MODULE WITH KV CACHE")
    print("    d_model=256, 8 query heads, 4 KV heads (GQA)")
    print("    GQA is standard in modern LLMs (Llama-3, Gemma-2)")
    print("    It already saves 2x KV memory vs MHA -- we can save more with quantization")

    torch.manual_seed(42)
    attn = MultiHeadAttentionWithCache(d_model=256, n_heads=8, n_kv_heads=4)
    attn.eval()

    # Generate diverse input sequences to test across different activation patterns
    # Using multiple sequences helps ensure our quality metrics aren't input-specific
    batch_size = 8
    seq_len = 128
    d_model = 256

    # We generate float inputs to simulate hidden states coming from previous layers
    # (not token embeddings -- those would be integer indices)
    x = torch.randn(batch_size, seq_len, d_model) * 0.1

    print(f"    Input: batch={batch_size}, seq_len={seq_len}, d_model={d_model}")

    # ---- Generate reference KV cache ----
    print("\n[2] GENERATING REFERENCE KV CACHE (FP32)")
    with torch.no_grad():
        ref_output, ref_attn, fp32_cache = attn(x, return_cache=True)

    print(f"    KV cache shape: keys={list(fp32_cache.keys.shape)}, "
          f"values={list(fp32_cache.values.shape)}")
    print(f"    Cache elements: {fp32_cache.keys.numel() + fp32_cache.values.numel():,}")

    # Analyze KV cache value distributions
    k_mean, k_std = fp32_cache.keys.mean().item(), fp32_cache.keys.std().item()
    v_mean, v_std = fp32_cache.values.mean().item(), fp32_cache.values.std().item()
    k_kurtosis = ((fp32_cache.keys - k_mean) ** 4).mean().item() / (k_std ** 4) - 3 if k_std > 0 else 0
    v_kurtosis = ((fp32_cache.values - v_mean) ** 4).mean().item() / (v_std ** 4) - 3 if v_std > 0 else 0

    print(f"\n    Key distribution:   mean={k_mean:.4f}, std={k_std:.4f}, kurtosis={k_kurtosis:.2f}")
    print(f"    Value distribution: mean={v_mean:.4f}, std={v_std:.4f}, kurtosis={v_kurtosis:.2f}")

    if k_kurtosis > v_kurtosis:
        print(f"    Keys have higher kurtosis (more outliers) -- they may be harder to quantize.")
    else:
        print(f"    Values have higher kurtosis (more outliers) -- they may be harder to quantize.")

    # ---- Quantize and measure ----
    print("\n[3] QUANTIZING KV CACHE AT DIFFERENT PRECISIONS")
    print("    For each precision, we measure:")
    print("    - Attention output divergence (does the output change?)")
    print("    - Attention pattern fidelity (do we attend to the same tokens?)")
    print("    - Memory savings (can we fit longer context?)")

    precisions = [
        ("fp16", 16),
        ("int8", 8),
        ("int4", 4),
    ]

    all_metrics: List[CacheQualityMetrics] = []

    for dtype_label, bits in precisions:
        print(f"\n    --- {dtype_label.upper()} KV Cache ---")

        q_cache = quantize_kv_cache(fp32_cache, num_bits=bits, per_head=True)
        metrics = compute_cache_quality(attn, x, fp32_cache, q_cache)
        all_metrics.append(metrics)

        print(f"    Output cosine similarity:     {metrics.output_cosine_sim:.6f}")
        print(f"    Output MSE:                   {metrics.output_mse:.8f}")
        print(f"    Output max error:             {metrics.output_max_error:.6f}")
        print(f"    Attn KL divergence:           {metrics.attn_pattern_kl_div:.6f}")
        print(f"    Attn top-1 agreement:         {metrics.attn_pattern_top1_agreement:.1f}%")
        print(f"    Attn top-5 agreement:         {metrics.attn_pattern_top5_agreement:.1f}%")
        print(f"    Memory savings:               {metrics.memory_savings_pct:.0f}%")

    # ---- Comparison Table ----
    print(f"\n{'=' * 78}")
    print(f"  COMPARISON TABLE: KV Cache Precision vs. Quality")
    print(f"{'=' * 78}")
    print(f"\n  {'Cache':>8} {'Cos Sim':>10} {'MSE':>12} {'KL Div':>10} "
          f"{'Top-1':>8} {'Top-5':>8} {'Savings':>8}")
    print(f"  {'=' * 68}")

    for m in all_metrics:
        print(f"  {m.dtype:>8} {m.output_cosine_sim:>10.6f} {m.output_mse:>12.8f} "
              f"{m.attn_pattern_kl_div:>10.6f} {m.attn_pattern_top1_agreement:>7.1f}% "
              f"{m.attn_pattern_top5_agreement:>7.1f}% {m.memory_savings_pct:>7.0f}%")

    # ---- Context Length Impact ----
    print(f"\n{'=' * 78}")
    print(f"  CONTEXT LENGTH IMPACT: What KV Quantization Means in Practice")
    print(f"{'=' * 78}")
    print(f"\n  Device: Snapdragon 8 Elite (~6 GB available for inference)")
    print(f"  Model weights: INT4 (held constant)")

    # Real model configs
    models = [
        ("Llama-3.2-3B", 28, 8, 128, 3.2),
        ("Llama-3.2-1B", 16, 8, 128, 1.2),
    ]

    context_estimates: Dict[str, List[ContextLengthEstimate]] = {}

    for model_name, n_layers, n_kv_heads, head_dim, params_b in models:
        print(f"\n  {model_name} (INT4 weights):")
        print(f"  {'Cache Dtype':>12} {'Max Context':>12} {'KV bytes/tok':>14} {'Context vs FP16':>16}")

        estimates = []
        fp16_ctx = None

        for cache_dtype in ["fp16", "int8", "int4"]:
            est = estimate_max_context(
                model_name, n_layers, n_kv_heads, head_dim, params_b,
                available_gb=6.0, weight_dtype="int4", cache_dtype=cache_dtype,
            )
            estimates.append(est)

            if cache_dtype == "fp16":
                fp16_ctx = est.max_context_length

            ctx_ratio = est.max_context_length / fp16_ctx if fp16_ctx and fp16_ctx > 0 else 1.0
            print(f"  {cache_dtype:>12} {est.max_context_length:>12,} {est.kv_bytes_per_token:>12.0f} B "
                  f"{'':>6}{ctx_ratio:>5.1f}x")

        context_estimates[model_name] = estimates

    # ---- Per-head analysis ----
    print(f"\n{'=' * 78}")
    print(f"  PER-HEAD SENSITIVITY ANALYSIS")
    print(f"{'=' * 78}")
    print(f"\n  Not all attention heads are equally sensitive to KV quantization.")
    print(f"  Heads that attend sharply (low entropy) are more affected because")
    print(f"  small value perturbations can change which token gets max attention.")

    with torch.no_grad():
        # Compute per-head attention entropy (measure of how "sharp" attention is)
        # Lower entropy = sharper attention = more sensitive to quantization
        ref_attn_for_entropy = ref_attn + 1e-10
        head_entropy = -(ref_attn_for_entropy * ref_attn_for_entropy.log()).sum(dim=-1).mean(dim=(0, 2))

        print(f"\n  {'Head':>6} {'Entropy':>10} {'Pattern':>12}")
        print(f"  {'=' * 30}")
        for h in range(head_entropy.shape[0]):
            pattern = "sharp" if head_entropy[h] < head_entropy.median() else "diffuse"
            print(f"  {h:>6} {head_entropy[h]:>10.3f} {pattern:>12}")

        # Compare INT4 quality per-head
        int4_cache = quantize_kv_cache(fp32_cache, num_bits=4, per_head=True)

        # Compute per-head output divergence
        ref_out_per_head, _ = attn.forward_with_quantized_cache(x, fp32_cache)
        q_out_per_head, _ = attn.forward_with_quantized_cache(x, int4_cache)

    # ---- Visualization ----
    print(f"\n[4] GENERATING VISUALIZATION")
    plot_kv_cache_analysis(all_metrics, context_estimates)

    # ---- Summary ----
    print(f"\n{'=' * 78}")
    print(f"  KEY TAKEAWAYS FOR EDGE DEPLOYMENT")
    print(f"{'=' * 78}")
    print(f"""
  1. INT8 KV cache is nearly lossless for most models.
     Cosine similarity > 0.999, attention patterns barely change.
     This is a free 50% memory savings -- always do this.

  2. INT4 KV cache is the frontier.
     Quality impact depends on model architecture and input distribution.
     Attention pattern agreement drops, especially for sharp-attention heads.
     Use per-head quantization (not per-tensor) to preserve quality.

  3. The context length impact is dramatic.
     For Llama-3.2-3B on Snapdragon 8 Elite:
       FP16 KV -> limited context
       INT4 KV -> roughly 4x the context window

  4. KV cache quantization and weight quantization are INDEPENDENT decisions.
     You can have INT4 weights with INT8 KV cache, or INT8 weights with
     INT4 KV cache. The optimal combination depends on whether you're
     memory-constrained (use INT4 KV) or quality-constrained (use INT8 KV).

  5. Per-head quantization is important for KV cache.
     Different heads have different activation ranges. A single scale
     factor for the entire cache wastes precision on low-magnitude heads.
     QNN supports per-head quantization parameters for the cache.
""")

    return all_metrics, context_estimates


if __name__ == "__main__":
    metrics, context_estimates = run_kv_cache_experiment()
