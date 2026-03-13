#!/usr/bin/env python3
"""
03_operator_breakdown.py
========================
Profile and rank operators by time.  Identify which ops are "NPU-friendly"
(regular, parallelizable matmuls) vs "CPU-fallback" candidates (custom ops,
dynamic shapes, unsupported activations).

WHY THIS FILE EXISTS
--------------------
Not every PyTorch operator has a direct mapping to every NPU.  On Qualcomm's
QNN/SNPE runtime, when an operator doesn't have a native NPU implementation,
it falls back to CPU execution.  This fallback is EXPENSIVE because:

  1. Data must be copied from NPU memory to CPU memory (and back)
  2. The CPU is slower than the NPU for tensor operations
  3. The pipeline stalls -- NPU sits idle while CPU processes

This script builds a "NPU compatibility scorer" that flags operators likely
to cause fallback.  It's not a replacement for QNN's actual compatibility
checker, but it teaches the METHODOLOGY of thinking about hardware mapping.

MAPPING TO TRAINIUM / NEURON SDK
---------------------------------
On Trainium, the Neuron compiler would fail or generate suboptimal code for
certain operator patterns.  I learned to check operator compatibility BEFORE
deploying to hardware.  The same discipline applies to Qualcomm:

  1. Profile to get the operator list
  2. Check each operator against the target hardware's supported op set
  3. Replace/rewrite unsupported ops BEFORE attempting deployment
  4. Re-profile to verify the fix didn't introduce regressions
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model (same SmallGPT architecture, self-contained)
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
# NPU Compatibility Classification
# ---------------------------------------------------------------------------

class NPUCompatibility(Enum):
    """Classification of operator compatibility with typical edge NPUs.

    WHY three levels?

    NATIVE:   The op maps directly to an NPU instruction or a small sequence
              of NPU instructions.  No data transfer penalty.  Examples:
              matmul, conv2d, relu, add, multiply.

    EMULATED: The op doesn't have a native NPU instruction but can be
              implemented using a combination of native ops.  Some overhead
              but stays on NPU.  Examples: GELU (via tanh approximation),
              LayerNorm (via mean + variance + scale).

    FALLBACK: The op MUST run on CPU because it involves control flow,
              dynamic shapes, or operations the NPU can't handle at all.
              This triggers a costly NPU->CPU->NPU data transfer.
              Examples: custom Python ops, dynamic indexing, scatter/gather
              with data-dependent indices.
    """
    NATIVE = "NATIVE"       # Direct NPU mapping, full speed
    EMULATED = "EMULATED"   # Can run on NPU via decomposition, some overhead
    FALLBACK = "FALLBACK"   # Must fall back to CPU, significant penalty


@dataclass
class OperatorInfo:
    """Detailed information about a profiled operator.

    WHY track all these fields?  Because the optimization decision depends
    on multiple factors:
      - An op that's FALLBACK but only 0.1% of time?  Ignore it.
      - An op that's NATIVE but 60% of time?  That's your optimization target
        (quantize it, fuse it with neighbors).
      - An op that's FALLBACK and 15% of time?  CRITICAL -- rewrite it.
    """
    name: str
    self_cpu_time_us: float
    total_cpu_time_us: float
    call_count: int
    cpu_memory_usage: int
    compatibility: NPUCompatibility = NPUCompatibility.NATIVE
    time_percentage: float = 0.0
    notes: str = ""


# ---------------------------------------------------------------------------
# The NPU Compatibility Scorer
# ---------------------------------------------------------------------------

# WHY a static mapping?  In production, you'd query the QNN SDK's op support
# matrix.  Here, we create a representative mapping based on publicly known
# NPU capabilities of Qualcomm Hexagon DSP / HTP (Hexagon Tensor Processor).

# These mappings are APPROXIMATE and based on common NPU capabilities.
# The actual mapping depends on the specific Qualcomm SoC and QNN SDK version.

NPU_OP_MAPPING: Dict[str, Tuple[NPUCompatibility, str]] = {
    # --- NATIVE: These ops map directly to NPU instructions ---
    "aten::mm": (NPUCompatibility.NATIVE,
                 "Matrix multiply -- the bread and butter of NPU compute. "
                 "Hexagon HTP has dedicated matrix multiply units."),
    "aten::bmm": (NPUCompatibility.NATIVE,
                  "Batched matrix multiply -- native on most NPUs."),
    "aten::matmul": (NPUCompatibility.NATIVE,
                     "General matrix multiply -- dispatches to mm/bmm."),
    "aten::addmm": (NPUCompatibility.NATIVE,
                    "Fused bias-add + matmul -- highly optimized on NPUs."),
    "aten::linear": (NPUCompatibility.NATIVE,
                     "Linear layer -- compiled to matmul + optional bias add."),
    "aten::add": (NPUCompatibility.NATIVE,
                  "Element-wise add (residual connections) -- trivial on NPU."),
    "aten::mul": (NPUCompatibility.NATIVE,
                  "Element-wise multiply -- trivial on NPU."),
    "aten::relu": (NPUCompatibility.NATIVE,
                   "ReLU -- simple comparison, native on all NPUs."),
    "aten::embedding": (NPUCompatibility.NATIVE,
                        "Table lookup -- native as a gather operation."),
    "aten::softmax": (NPUCompatibility.NATIVE,
                      "Softmax -- has dedicated NPU implementations."),
    "aten::_softmax": (NPUCompatibility.NATIVE,
                       "Internal softmax implementation."),

    # --- EMULATED: These ops work on NPU but via decomposition ---
    "aten::gelu": (NPUCompatibility.EMULATED,
                   "GELU activation -- no direct NPU instruction. Decomposed into "
                   "tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))). "
                   "Works but costs more cycles than ReLU."),
    "aten::layer_norm": (NPUCompatibility.EMULATED,
                         "LayerNorm -- decomposed into mean, variance, scale, shift. "
                         "Each sub-op is native but the composition has overhead."),
    "aten::native_layer_norm": (NPUCompatibility.EMULATED,
                                "LayerNorm internal implementation."),
    "aten::silu": (NPUCompatibility.EMULATED,
                   "SiLU/Swish -- x * sigmoid(x). Decomposed into sigmoid + mul."),
    "aten::masked_fill": (NPUCompatibility.EMULATED,
                          "Causal mask application -- can be done via select + fill "
                          "on NPU, but requires shape-aware compilation."),
    "aten::masked_fill_": (NPUCompatibility.EMULATED,
                           "In-place masked fill."),

    # --- FALLBACK: These ops likely need CPU execution ---
    "aten::nonzero": (NPUCompatibility.FALLBACK,
                      "Data-dependent output shape -- NPU can't predict output "
                      "tensor size, so it falls back to CPU."),
    "aten::scatter": (NPUCompatibility.FALLBACK,
                      "Irregular memory access patterns are hard for NPUs "
                      "with fixed-stride DMA engines."),
    "aten::index_select": (NPUCompatibility.FALLBACK,
                           "Dynamic indexing -- NPU prefers static shapes."),
    "aten::where": (NPUCompatibility.FALLBACK,
                    "Conditional selection -- data-dependent control flow."),
    "aten::sort": (NPUCompatibility.FALLBACK,
                   "Sorting is inherently serial -- not suitable for NPU."),
    "aten::topk": (NPUCompatibility.FALLBACK,
                   "Top-k requires partial sort -- CPU is often faster."),
    "aten::unique": (NPUCompatibility.FALLBACK,
                     "Data-dependent output -- must run on CPU."),
}

# Substring-based fallback rules for ops not in the explicit mapping.
# WHY substring matching?  Because PyTorch ops often have variant names
# (e.g., aten::add vs aten::add_ vs aten::add.Tensor).  We want to catch
# all variants without listing every one.
NPU_FRIENDLY_SUBSTRINGS = {"mm", "linear", "add", "mul", "relu", "conv", "embedding", "softmax"}
NPU_EMULATED_SUBSTRINGS = {"norm", "gelu", "silu", "sigmoid", "tanh", "mask"}
NPU_FALLBACK_SUBSTRINGS = {"scatter", "gather", "nonzero", "sort", "topk", "unique", "where", "index"}


def classify_operator(op_name: str) -> Tuple[NPUCompatibility, str]:
    """Classify a PyTorch operator for NPU compatibility.

    WHY this function?  Because the gap between "runs in PyTorch" and "runs
    efficiently on an NPU" is where most edge deployment problems live.

    On Qualcomm's QNN, the model is compiled (ONNX -> QNN IR -> Hexagon binary).
    During compilation, unsupported ops cause errors or fallbacks.  Catching
    these EARLY (in PyTorch profiling) saves days of debugging on device.

    On Trainium, I had the same experience: certain op patterns would cause
    the Neuron compiler to bail out or generate inefficient HLO.  Pre-checking
    op compatibility became a standard part of my workflow.
    """
    # First check explicit mapping.
    if op_name in NPU_OP_MAPPING:
        return NPU_OP_MAPPING[op_name]

    # Then check substring-based rules.
    name_lower = op_name.lower()

    for substr in NPU_FALLBACK_SUBSTRINGS:
        if substr in name_lower:
            return (NPUCompatibility.FALLBACK,
                    f"Matched fallback pattern '{substr}' -- likely needs CPU execution.")

    for substr in NPU_EMULATED_SUBSTRINGS:
        if substr in name_lower:
            return (NPUCompatibility.EMULATED,
                    f"Matched emulated pattern '{substr}' -- can run on NPU via decomposition.")

    for substr in NPU_FRIENDLY_SUBSTRINGS:
        if substr in name_lower:
            return (NPUCompatibility.NATIVE,
                    f"Matched native pattern '{substr}' -- direct NPU mapping expected.")

    # Default: assume NATIVE for simple ops (copy, contiguous, reshape, etc.)
    # These are memory operations that NPUs handle natively.
    # WHY default to NATIVE?  Because most PyTorch ops are simple tensor
    # manipulations (reshape, transpose, contiguous) that any hardware can do.
    # We'd rather flag FALSE NEGATIVES (missed fallbacks) by being conservative
    # with FALLBACK classification, then investigate the EMULATED/FALLBACK ops.
    return (NPUCompatibility.NATIVE,
            "Default classification -- verify against QNN op support matrix.")


# ---------------------------------------------------------------------------
# Profiling and analysis
# ---------------------------------------------------------------------------

def profile_and_classify(
    model: nn.Module,
    input_ids: torch.Tensor,
    num_warmup: int = 3,
    num_profile: int = 5,
) -> List[OperatorInfo]:
    """Profile the model and classify each operator for NPU compatibility.

    WHY combine profiling with classification?  Because timing data without
    hardware context is useless.  Knowing that softmax takes 5% of time is
    only actionable if you ALSO know whether softmax runs on NPU or CPU.
    """
    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_ids)

    # Profile
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        with torch.no_grad():
            for _ in range(num_profile):
                _ = model(input_ids)

    # Extract and classify
    key_averages = prof.key_averages()
    total_self_time = sum(e.self_cpu_time_total for e in key_averages)

    operators: List[OperatorInfo] = []
    for event in key_averages:
        compatibility, notes = classify_operator(event.key)
        pct = (event.self_cpu_time_total / total_self_time * 100) if total_self_time > 0 else 0.0
        operators.append(OperatorInfo(
            name=event.key,
            self_cpu_time_us=event.self_cpu_time_total,
            total_cpu_time_us=event.cpu_time_total,
            call_count=event.count,
            cpu_memory_usage=event.cpu_memory_usage,
            compatibility=compatibility,
            time_percentage=pct,
            notes=notes,
        ))

    # Sort by self CPU time (descending)
    operators.sort(key=lambda x: x.self_cpu_time_us, reverse=True)
    return operators


def compute_npu_coverage_score(operators: List[OperatorInfo]) -> Dict[str, float]:
    """Compute an overall NPU coverage score for the model.

    WHY a single score?  Because stakeholders (product managers, hardware
    engineers) need a quick answer to "how well does this model fit our NPU?"

    The score is weighted by time: an op that takes 50% of compute time
    matters 50x more than one that takes 1%.

    Score interpretation:
      90-100%: Excellent NPU fit.  Most compute maps natively.
      70-89%:  Good fit with some emulation overhead.
      50-69%:  Moderate fit.  Significant optimization needed.
      <50%:    Poor fit.  Consider a different model architecture.
    """
    native_time = sum(op.self_cpu_time_us for op in operators
                      if op.compatibility == NPUCompatibility.NATIVE)
    emulated_time = sum(op.self_cpu_time_us for op in operators
                        if op.compatibility == NPUCompatibility.EMULATED)
    fallback_time = sum(op.self_cpu_time_us for op in operators
                        if op.compatibility == NPUCompatibility.FALLBACK)
    total_time = native_time + emulated_time + fallback_time

    if total_time == 0:
        return {"native_pct": 0, "emulated_pct": 0, "fallback_pct": 0, "npu_score": 0}

    native_pct = native_time / total_time * 100
    emulated_pct = emulated_time / total_time * 100
    fallback_pct = fallback_time / total_time * 100

    # WHY this scoring formula?
    # Native ops get full credit (1.0), emulated ops get partial (0.7),
    # fallback ops get zero.  The 0.7 factor for emulated ops reflects
    # ~30% overhead from decomposition (empirical estimate from NPU work).
    npu_score = (native_pct * 1.0 + emulated_pct * 0.7 + fallback_pct * 0.0)

    return {
        "native_pct": native_pct,
        "emulated_pct": emulated_pct,
        "fallback_pct": fallback_pct,
        "npu_score": npu_score,
    }


def print_operator_report(operators: List[OperatorInfo]) -> None:
    """Print the full operator breakdown with NPU compatibility annotations."""

    print(f"\n  {'#':>3} {'Operator':<40} {'Self Time':>10} {'%':>6} {'NPU Status':<10} {'Calls':>6}")
    print("  " + "-" * 78)

    for i, op in enumerate(operators[:25], 1):
        # Color-code the compatibility for visual scanning.
        status_str = op.compatibility.value
        time_str = f"{op.self_cpu_time_us:.0f}us"
        print(
            f"  {i:>3} {op.name:<40} {time_str:>10} {op.time_percentage:>5.1f}% "
            f"{status_str:<10} {op.call_count:>6}"
        )

    print()


def print_compatibility_details(operators: List[OperatorInfo]) -> None:
    """Print detailed compatibility notes for non-NATIVE operators.

    WHY show details?  Because the FIX for an emulated/fallback op depends
    on WHY it's not native.  GELU can be replaced with ReLU (architecture
    change).  LayerNorm can be fused (compiler optimization).  Data-dependent
    ops need algorithmic redesign.
    """
    non_native = [op for op in operators
                  if op.compatibility != NPUCompatibility.NATIVE and op.time_percentage > 0.5]

    if not non_native:
        print("\n  All significant operators are NPU-native. Excellent!")
        return

    print("\n  --- Non-Native Operators (> 0.5% of time) ---")
    print()
    for op in non_native:
        print(f"  [{op.compatibility.value}] {op.name}")
        print(f"    Time: {op.self_cpu_time_us:.0f} us ({op.time_percentage:.1f}%)")
        print(f"    Note: {op.notes}")
        if op.compatibility == NPUCompatibility.EMULATED:
            print(f"    Action: Consider replacing with NPU-native alternative or "
                  f"relying on compiler decomposition.")
        elif op.compatibility == NPUCompatibility.FALLBACK:
            print(f"    Action: CRITICAL -- This op will cause NPU->CPU->NPU transfer. "
                  f"Rewrite or remove if possible.")
        print()


def analyze_operator_categories(operators: List[OperatorInfo]) -> None:
    """Group operators into semantic categories and analyze distribution.

    WHY categorize?  Because individual ops are too granular for high-level
    reasoning.  We want to know: "How much time is spent in attention vs FFN
    vs overhead?"  This tells us which COMPONENT to optimize.
    """
    categories: Dict[str, float] = {
        "MatMul/Linear": 0.0,
        "Attention (softmax, mask)": 0.0,
        "Normalization": 0.0,
        "Activation (GELU, etc.)": 0.0,
        "Embedding": 0.0,
        "Memory (copy, reshape)": 0.0,
        "Other": 0.0,
    }

    for op in operators:
        name = op.name.lower()
        time = op.self_cpu_time_us

        if any(s in name for s in ["mm", "matmul", "linear", "addmm", "gemm"]):
            categories["MatMul/Linear"] += time
        elif any(s in name for s in ["softmax", "mask", "_softmax"]):
            categories["Attention (softmax, mask)"] += time
        elif any(s in name for s in ["norm", "layer_norm"]):
            categories["Normalization"] += time
        elif any(s in name for s in ["gelu", "relu", "silu", "sigmoid", "tanh"]):
            categories["Activation (GELU, etc.)"] += time
        elif "embedding" in name:
            categories["Embedding"] += time
        elif any(s in name for s in ["copy", "contiguous", "reshape", "view", "transpose", "expand", "to"]):
            categories["Memory (copy, reshape)"] += time
        else:
            categories["Other"] += time

    total = sum(categories.values())
    if total == 0:
        return

    print("\n  --- Operator Category Distribution ---")
    print(f"\n  {'Category':<30} {'Time (us)':>12} {'%':>6}  Bar")
    print("  " + "-" * 65)

    for cat, time_us in sorted(categories.items(), key=lambda x: -x[1]):
        pct = time_us / total * 100
        bar = "#" * int(pct / 2)
        print(f"  {cat:<30} {time_us:>12.0f} {pct:>5.1f}%  |{bar}")

    print()

    # WHY highlight the MatMul percentage specifically?
    # Because MatMul is the op that NPUs accelerate MOST.  If MatMul dominates,
    # the model is a good NPU candidate.  If "Other" or "Memory" dominates,
    # the model may not benefit much from NPU acceleration.
    matmul_pct = categories["MatMul/Linear"] / total * 100
    if matmul_pct > 50:
        print(f"  MatMul/Linear is {matmul_pct:.0f}% of compute -- EXCELLENT NPU candidate.")
        print(f"  The NPU's matrix multiply units will be well-utilized.")
    elif matmul_pct > 30:
        print(f"  MatMul/Linear is {matmul_pct:.0f}% of compute -- GOOD NPU candidate.")
        print(f"  But check if non-MatMul ops cause unnecessary CPU fallback.")
    else:
        print(f"  MatMul/Linear is only {matmul_pct:.0f}% of compute -- INVESTIGATE.")
        print(f"  The model may have unusual overhead that limits NPU utilization.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("  SCRIPT 03: Operator Breakdown & NPU Compatibility Analysis")
    print("  Profiling operators and checking hardware mapping readiness.")
    print("=" * 80)

    # --- Build model ---
    config = SmallGPTConfig()
    model = SmallGPT(config)
    model.eval()

    # --- Profile ---
    seq_len = 128
    input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
    print(f"\n  [Setup] SmallGPT ({sum(p.numel() for p in model.parameters()):,} params)")
    print(f"  [Setup] Input: batch=1, seq_len={seq_len}")
    print(f"\n  [Profiling] Running profiler with operator classification...")

    operators = profile_and_classify(model, input_ids)

    # --- Operator ranking ---
    print("\n" + "=" * 80)
    print("  OPERATOR RANKING BY SELF CPU TIME")
    print("=" * 80)
    print_operator_report(operators)

    # --- Category analysis ---
    print("=" * 80)
    print("  OPERATOR CATEGORY DISTRIBUTION")
    print("=" * 80)
    analyze_operator_categories(operators)

    # --- NPU compatibility score ---
    print("=" * 80)
    print("  NPU COMPATIBILITY SCORE")
    print("=" * 80)

    scores = compute_npu_coverage_score(operators)
    print(f"\n  Native ops (time-weighted):   {scores['native_pct']:>5.1f}%")
    print(f"  Emulated ops (time-weighted): {scores['emulated_pct']:>5.1f}%")
    print(f"  Fallback ops (time-weighted): {scores['fallback_pct']:>5.1f}%")
    print(f"\n  Overall NPU Score: {scores['npu_score']:.1f} / 100")

    if scores["npu_score"] >= 90:
        print("  Rating: EXCELLENT -- This model is an ideal NPU workload.")
    elif scores["npu_score"] >= 70:
        print("  Rating: GOOD -- Most compute maps to NPU, some emulation overhead.")
    elif scores["npu_score"] >= 50:
        print("  Rating: MODERATE -- Significant optimization needed for edge deployment.")
    else:
        print("  Rating: POOR -- Consider architecture changes for NPU compatibility.")

    # --- Compatibility details for non-native ops ---
    print("\n" + "=" * 80)
    print("  NON-NATIVE OPERATOR DETAILS")
    print("=" * 80)
    print_compatibility_details(operators)

    # --- Optimization recommendations ---
    print("=" * 80)
    print("  OPTIMIZATION RECOMMENDATIONS FOR EDGE DEPLOYMENT")
    print("=" * 80)
    print("""
  Based on the operator profile, here are targeted recommendations:

  1. GELU -> ReLU/SiLU:
     GELU is emulated on most NPUs.  If accuracy allows, switching to ReLU
     eliminates the decomposition overhead.  Many edge-optimized models
     (TinyLLaMA, Phi) use SiLU instead, which is simpler to emulate.

  2. LayerNorm Fusion:
     LayerNorm decomposes into mean + variance + scale + shift.  The QNN
     compiler should fuse these, but verify with qnn-profile.  If not
     fused, consider RMSNorm (used by LLaMA) which is simpler.

  3. Attention Pattern:
     Standard multi-head attention is NPU-friendly (it's all matmuls).
     BUT: the causal mask application (masked_fill) requires care.
     Ensure the mask is static (not data-dependent) so the compiler
     can optimize it.

  4. Quantization Impact:
     After quantizing to INT8/INT4, re-run this analysis.  Quantized ops
     may have DIFFERENT NPU mappings than FP32 ops.  Some NPUs have
     dedicated INT8 matmul units that are 2-4x faster than FP16.

  TRAINIUM PARALLEL:
  On Trainium, I discovered that certain attention patterns caused the
  Neuron compiler to generate suboptimal HLO.  The fix was to restructure
  the attention computation to match patterns the compiler recognized.
  The same approach applies to QNN: understand what the compiler expects,
  and structure your model accordingly.

  On Qualcomm's QNN/SNPE, not every PyTorch op has a direct NPU mapping.
  When an op falls back to CPU, you pay a data transfer penalty.  This
  analysis catches those cases BEFORE you deploy to device.
    """)


if __name__ == "__main__":
    main()
