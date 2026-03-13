#!/usr/bin/env python3
"""
01_pytorch_profiler_basics.py
=============================
Profile a hand-built GPT-2-style transformer using torch.profiler.

WHY THIS FILE EXISTS
--------------------
Before you can optimize *anything* on edge hardware, you need a baseline.
Profiling is the first step in any serious inference-optimization loop:

    instrument --> run --> identify hotspots --> optimize --> re-measure

This script builds a small GPT-2-like model FROM SCRATCH (no HuggingFace
dependency) so we control every layer and can reason about every operator
that shows up in the profiler trace.

MAPPING TO TRAINIUM / NEURON SDK EXPERIENCE
--------------------------------------------
On AWS Trainium, I used `neuron-profile` to capture similar data -- operator-
level timing, memory allocation, and execution traces.  The methodology is
identical: instrument --> run --> identify hotspots --> optimize --> re-measure.

The difference is the *backend*: `torch.profiler` instruments CPU/CUDA ops,
while `neuron-profile` instruments NeuronCore ops compiled via the Neuron
compiler (which emits HLO graphs).  The diagnostic workflow, however, is
exactly the same, and the mental model transfers 1:1.

MAPPING TO QUALCOMM EDGE INFERENCE
-----------------------------------
On Qualcomm's Hexagon NPU (via QNN / SNPE), you'd use `qnn-profile` or
Snapdragon Profiler.  The key insight is the same: find the operators that
dominate wall-clock time, check whether they map efficiently to the target
hardware, and iterate.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Why these hyperparameters?
# We want a model small enough to profile on a laptop CPU in seconds, but
# structurally identical to GPT-2 so that the operator mix (matmul, softmax,
# layernorm, GELU, residual add) is representative of real LLM inference.
# ---------------------------------------------------------------------------

@dataclass
class SmallGPTConfig:
    """Configuration for our mini GPT-2.

    WHY a dataclass?  It's self-documenting, immutable-friendly, and gives us
    free __repr__ for logging.  In production code I'd use this pattern for
    every model config -- it beats dictionaries because typos become errors.
    """
    vocab_size: int = 50257          # GPT-2 vocabulary size (BPE tokens)
    max_seq_len: int = 512           # Maximum sequence length we'll profile
    n_layers: int = 4                # 4 transformer blocks (GPT-2 small has 12)
    n_heads: int = 4                 # 4 attention heads (GPT-2 small has 12)
    hidden_dim: int = 256            # Embedding / hidden dimension
    ffn_dim: int = 1024              # Feed-forward intermediate dim (4x hidden)
    dropout: float = 0.0             # No dropout during inference profiling

    @property
    def head_dim(self) -> int:
        """Each head operates on hidden_dim // n_heads dimensions.

        WHY compute this as a property?  Because if someone changes n_heads
        without changing hidden_dim, we want head_dim to update automatically
        rather than silently using a stale value.
        """
        assert self.hidden_dim % self.n_heads == 0, (
            f"hidden_dim ({self.hidden_dim}) must be divisible by n_heads ({self.n_heads})"
        )
        return self.hidden_dim // self.n_heads


# ---------------------------------------------------------------------------
# Model components -- each is a building block of GPT-2.
# We build them by hand so we can see every nn.Linear, every LayerNorm,
# every activation in the profiler trace.
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head causal (masked) self-attention.

    WHY causal masking?  In autoregressive language models, token i can only
    attend to tokens 0..i.  This is enforced by a triangular mask applied
    before softmax.  On edge NPUs, this masking operation is cheap (it's just
    a fill + add), but the *attention matmul* is the expensive part.
    """

    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.config = config

        # WHY a single linear for Q, K, V?  It's a single large matmul instead
        # of three smaller ones.  On NPUs with fixed-size compute arrays, one
        # big matmul utilizes the hardware better than three small ones.
        self.qkv_proj = nn.Linear(config.hidden_dim, 3 * config.hidden_dim, bias=False)
        self.out_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)

        # Pre-compute the causal mask as a buffer (not a parameter).
        # WHY register_buffer?  So it moves to the right device automatically
        # and doesn't appear in optimizer param groups.
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer("causal_mask", mask.view(1, 1, config.max_seq_len, config.max_seq_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, seq_len, hidden_dim
        n_heads = self.config.n_heads
        head_dim = self.config.head_dim

        # Fused QKV projection -- one matmul, then split.
        qkv = self.qkv_proj(x)                           # (B, T, 3*C)
        q, k, v = qkv.split(C, dim=-1)                   # each (B, T, C)

        # Reshape for multi-head attention.
        q = q.view(B, T, n_heads, head_dim).transpose(1, 2)  # (B, n_heads, T, head_dim)
        k = k.view(B, T, n_heads, head_dim).transpose(1, 2)
        v = v.view(B, T, n_heads, head_dim).transpose(1, 2)

        # Scaled dot-product attention.
        # WHY scale by 1/sqrt(head_dim)?  Without scaling, the dot products
        # grow with head_dim, pushing softmax into saturation (near-zero
        # gradients during training, and numerically poor during inference).
        scale = 1.0 / math.sqrt(head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, n_heads, T, T)

        # Apply causal mask: set future positions to -inf so softmax zeroes them.
        attn_weights = attn_weights.masked_fill(
            self.causal_mask[:, :, :T, :T] == 0, float("-inf")
        )
        attn_weights = F.softmax(attn_weights, dim=-1)    # (B, n_heads, T, T)

        # Weighted sum of values.
        attn_output = torch.matmul(attn_weights, v)       # (B, n_heads, T, head_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(attn_output)


class FeedForward(nn.Module):
    """Position-wise feed-forward network with GELU activation.

    WHY GELU instead of ReLU?  GPT-2 uses GELU.  On edge NPUs, GELU may
    not have a native implementation and could fall back to a lookup table or
    CPU execution -- something we'd catch in the operator breakdown (script 03).
    """

    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_dim, config.ffn_dim, bias=False)
        self.fc2 = nn.Linear(config.ffn_dim, config.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """A single transformer block: LayerNorm -> Attention -> residual ->
    LayerNorm -> FFN -> residual.

    WHY pre-norm (LayerNorm before attention)?  GPT-2 actually uses post-norm,
    but pre-norm is more stable for training and is used by most modern LLMs
    (LLaMA, Mistral, etc.).  We use pre-norm here because it's what you'd
    encounter in production edge models.
    """

    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.hidden_dim)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connections -- critical for gradient flow during training,
        # and they show up as aten::add in the profiler trace.
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class SmallGPT(nn.Module):
    """A minimal GPT-2-style model for profiling purposes.

    Architecture:
        token_embedding + position_embedding
        --> N x TransformerBlock
        --> LayerNorm
        --> linear head (tied to embedding weights for parameter efficiency)
    """

    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.hidden_dim)

        # WHY tie the output head to the embedding?  It halves the parameter
        # count for the vocabulary projection, which matters on memory-
        # constrained edge devices.  GPT-2 does this too.
        self.head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.head.weight = self.token_emb.weight  # weight tying

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with small normal values.

        WHY?  Default PyTorch init can produce large activations that skew
        profiling (e.g., softmax sees extreme values -> different code path).
        Small init keeps activations in a reasonable range.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, f"Sequence length {T} exceeds max {self.config.max_seq_len}"

        # Position indices: 0, 1, 2, ..., T-1
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1, T)

        x = self.token_emb(input_ids) + self.pos_emb(positions)  # (B, T, C)

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        logits = self.head(x)  # (B, T, vocab_size)
        return logits

    def count_parameters(self) -> int:
        """Count total and per-component parameters."""
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Profiling results container
# ---------------------------------------------------------------------------

@dataclass
class ProfilingResult:
    """Structured container for profiling results.

    WHY a dataclass?  Because passing around raw dicts leads to key-typo bugs.
    A dataclass gives us autocomplete, type checking, and a clean __repr__.
    """
    model_name: str
    total_params: int
    input_shape: Tuple[int, int]  # (batch_size, seq_len)
    total_cpu_time_ms: float = 0.0
    total_self_cpu_time_ms: float = 0.0
    peak_memory_bytes: int = 0
    top_operators: List[dict] = field(default_factory=list)
    raw_table: str = ""


# ---------------------------------------------------------------------------
# Profiling logic
# ---------------------------------------------------------------------------

def profile_model(
    model: nn.Module,
    input_ids: torch.Tensor,
    num_warmup: int = 3,
    num_profile: int = 5,
) -> ProfilingResult:
    """Profile a model's forward pass using torch.profiler.

    WHY warmup?  The first few forward passes may trigger lazy initialization
    (JIT compilation, memory allocator warm-up, CUDA kernel caching).  We want
    to measure steady-state performance, not cold-start overhead.

    On Trainium, the Neuron compiler does ahead-of-time compilation, so the
    "warmup" concept maps to "compilation + first execution with tracing".
    On Qualcomm QNN, the model is compiled to a .dlc ahead of time, so warmup
    is less of an issue -- but the profiling methodology is the same.
    """
    model.eval()
    result = ProfilingResult(
        model_name=model.__class__.__name__,
        total_params=sum(p.numel() for p in model.parameters()),
        input_shape=tuple(input_ids.shape),
    )

    # --- Warmup phase ---
    # WHY do we explicitly warm up outside the profiler?
    # Because we don't want warmup iterations polluting our measurements.
    print(f"\n  [Warmup] Running {num_warmup} forward passes to stabilize measurements...")
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_ids)

    # --- Profiling phase ---
    # WHY profile_memory=True?  Memory allocation is often the bottleneck on
    # edge devices, not compute.  A 12 GB phone might only have 4 GB free for
    # AI workloads.  We need to know exactly how much memory each op uses.
    print(f"  [Profile] Running {num_profile} forward passes under torch.profiler...")

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        # WHY record_shapes?  Because operator cost depends on tensor shapes.
        # A matmul of (1, 128, 256) x (256, 1024) is very different from
        # (1, 1, 256) x (256, 1024) -- the former is prefill, the latter is
        # decode.  We need shapes to diagnose performance correctly.
        record_shapes=True,
        profile_memory=True,
        with_stack=False,  # Stack traces are expensive; skip for now
    ) as prof:
        with torch.no_grad():
            for _ in range(num_profile):
                _ = model(input_ids)

    # --- Extract results ---
    # WHY sort by self_cpu_time_total?  "Self time" excludes time spent in
    # child operators.  This gives us the TRUE hotspots -- the leaf operations
    # that actually consume compute cycles.
    key_averages = prof.key_averages()

    # Build the summary table string.
    result.raw_table = key_averages.table(
        sort_by="self_cpu_time_total",
        row_limit=20,
    )

    # Extract top operators into structured data.
    sorted_events = sorted(key_averages, key=lambda e: e.self_cpu_time_total, reverse=True)
    for event in sorted_events[:15]:
        result.top_operators.append({
            "name": event.key,
            "self_cpu_time_us": event.self_cpu_time_total,
            "cpu_time_us": event.cpu_time_total,
            "calls": event.count,
            "cpu_memory_usage_bytes": event.cpu_memory_usage,
        })

    # Compute totals.
    result.total_cpu_time_ms = sum(e.cpu_time_total for e in key_averages) / 1000.0
    result.total_self_cpu_time_ms = sum(e.self_cpu_time_total for e in key_averages) / 1000.0

    return result


def print_profiling_report(result: ProfilingResult) -> None:
    """Print a human-readable profiling report.

    WHY a dedicated print function?  Because profiling data is useless if it's
    not presented clearly.  In my Trainium work, I learned that the format of
    the report matters as much as the data -- a well-structured summary gets
    acted on, a wall of numbers gets ignored.
    """
    print("\n" + "=" * 80)
    print("  PYTORCH PROFILER REPORT")
    print("=" * 80)
    print(f"\n  Model:            {result.model_name}")
    print(f"  Parameters:       {result.total_params:,}")
    print(f"  Parameter Memory: ~{result.total_params * 4 / 1024 / 1024:.1f} MB (FP32)")
    print(f"  Input Shape:      batch={result.input_shape[0]}, seq_len={result.input_shape[1]}")
    print(f"\n  Total CPU Time:      {result.total_cpu_time_ms:.2f} ms")
    print(f"  Total Self CPU Time: {result.total_self_cpu_time_ms:.2f} ms")

    print("\n  --- Top Operators by Self CPU Time ---")
    print(f"  {'Operator':<45} {'Self Time (us)':>14} {'Total Time (us)':>15} {'Calls':>6}")
    print("  " + "-" * 82)
    for op in result.top_operators[:10]:
        print(
            f"  {op['name']:<45} "
            f"{op['self_cpu_time_us']:>14.1f} "
            f"{op['cpu_time_us']:>15.1f} "
            f"{op['calls']:>6}"
        )

    # --- Interpretation ---
    # WHY interpret the results here?  Raw numbers don't tell a story.
    # An engineer looking at this should immediately understand what to
    # optimize and WHY.
    print("\n  --- Interpretation ---")
    if result.top_operators:
        top_op = result.top_operators[0]
        top_pct = (top_op["self_cpu_time_us"] / (result.total_self_cpu_time_ms * 1000)) * 100
        print(f"  Hottest operator: {top_op['name']} ({top_pct:.1f}% of self-time)")
        print(f"  This is the #1 target for optimization on ANY hardware target.")

    # Count matmul-like vs other ops
    matmul_time = sum(
        op["self_cpu_time_us"] for op in result.top_operators
        if "mm" in op["name"].lower() or "matmul" in op["name"].lower()
        or "linear" in op["name"].lower() or "addmm" in op["name"].lower()
        or "gemm" in op["name"].lower()
    )
    total_time = result.total_self_cpu_time_ms * 1000
    if total_time > 0:
        matmul_pct = matmul_time / total_time * 100
        print(f"\n  MatMul/Linear ops: {matmul_pct:.1f}% of self-time")
        print(f"  Non-MatMul ops:    {100 - matmul_pct:.1f}% of self-time")
        if matmul_pct > 60:
            print("  --> Model is compute-bound (good for NPU acceleration)")
        else:
            print("  --> Model has significant non-matmul overhead (check for CPU fallback ops)")

    print("\n" + "=" * 80)


def print_raw_profiler_table(result: ProfilingResult) -> None:
    """Print the raw torch.profiler table for detailed inspection."""
    print("\n  --- Raw Profiler Table (top 20 by self CPU time) ---")
    print(result.raw_table)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main profiling workflow.

    This function demonstrates the complete profiling loop:
    1. Build model
    2. Create representative input
    3. Profile
    4. Analyze results
    5. (In production) Optimize and re-profile

    On Neuron SDK, I used neuron-profile to capture similar data.  The
    methodology is identical: instrument --> run --> identify hotspots -->
    optimize --> re-measure.  The tools change, the workflow doesn't.
    """

    print("=" * 80)
    print("  SCRIPT 01: PyTorch Profiler Basics")
    print("  Building a small GPT-2-like model from scratch and profiling it.")
    print("=" * 80)

    # --- Step 1: Build the model ---
    config = SmallGPTConfig()
    model = SmallGPT(config)
    model.eval()

    print(f"\n  [Model] Built SmallGPT with {model.count_parameters():,} parameters")
    print(f"  [Model] Config: {config}")

    # --- Step 2: Create representative input ---
    # WHY random input?  For profiling, we only care about tensor shapes and
    # dtypes -- the actual values don't affect operator timing (matmul takes
    # the same time regardless of the numbers being multiplied).
    batch_size = 1
    seq_len = 128  # Typical edge inference prompt length
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    print(f"  [Input] Shape: batch={batch_size}, seq_len={seq_len}")
    print(f"  [Input] Using random token IDs (values don't affect profiling)")

    # --- Step 3: Profile ---
    print("\n  [Profiling] Starting torch.profiler instrumentation...")
    result = profile_model(model, input_ids, num_warmup=3, num_profile=5)

    # --- Step 4: Analyze ---
    print_profiling_report(result)
    print_raw_profiler_table(result)

    # --- Step 5: Profile at different sequence lengths ---
    # WHY?  Because inference cost is NOT linear with sequence length for
    # attention-heavy models.  Attention is O(n^2) in sequence length during
    # prefill.  We need to understand this scaling behavior to set appropriate
    # SLAs for different input lengths.
    print("\n" + "=" * 80)
    print("  SEQUENCE LENGTH SCALING ANALYSIS")
    print("=" * 80)
    print(f"\n  {'Seq Len':>8} {'Self CPU Time (ms)':>20} {'Relative to 64':>16}")
    print("  " + "-" * 46)

    baseline_time: Optional[float] = None
    for seq_len in [32, 64, 128, 256]:
        input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
        r = profile_model(model, input_ids, num_warmup=2, num_profile=3)
        if baseline_time is None and seq_len == 64:
            baseline_time = r.total_self_cpu_time_ms
        ratio = r.total_self_cpu_time_ms / baseline_time if baseline_time else 0.0
        print(f"  {seq_len:>8} {r.total_self_cpu_time_ms:>20.2f} {ratio:>16.2f}x")

    print("\n  NOTE: If time grows faster than linearly, attention's O(n^2) cost dominates.")
    print("  On edge devices, this means long prompts may blow past latency budgets.")
    print("  Solution: KV-cache (script 03_kv_cache/) or sliding-window attention.")

    # --- Key takeaway ---
    print("\n" + "=" * 80)
    print("  KEY TAKEAWAY")
    print("=" * 80)
    print("""
  Profiling is not optional -- it's step ONE of any optimization effort.

  On Trainium, I used neuron-profile to capture operator-level traces and
  discovered that certain attention patterns caused the Neuron compiler to
  generate suboptimal HLO.  The same diagnostic approach applies to QNN:

    1. Profile with torch.profiler (or qnn-profile on device)
    2. Identify the top-N operators by wall-clock time
    3. Check if those operators have efficient NPU mappings
    4. Optimize (quantize, fuse, reshape) the bottleneck ops
    5. Re-profile to confirm improvement

  This loop is universal across Trainium, Qualcomm Hexagon, Apple ANE,
  and every other inference accelerator.
    """)


if __name__ == "__main__":
    main()
