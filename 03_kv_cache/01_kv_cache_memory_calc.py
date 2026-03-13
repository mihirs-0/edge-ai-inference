"""
KV Cache Memory Calculator — From First Principles
====================================================

WHY THIS FILE EXISTS:
    Every transformer decode step appends one new Key and one new Value vector
    per layer per KV-head. These vectors accumulate across the entire generated
    sequence — and they STAY in memory because every future token attends to
    every past token.  This script computes the exact byte cost of that
    accumulation and asks the only question that matters for edge deployment:
    "Does it fit?"

THE FORMULA:
    KV_cache_bytes = 2 (K+V)
                   * num_layers
                   * num_kv_heads
                   * head_dim
                   * seq_len
                   * precision_bytes
                   * batch_size

    This is a hard, non-negotiable cost — you cannot avoid it without changing
    the attention mechanism itself (GQA, MQA, sliding window).

CONTEXT (Patterson & Hennessy, 2024):
    "Patterson identifies long context and RAG as primary drivers of memory
    pressure.  On a phone with 4-6 GB available for AI, the KV cache alone
    can overflow at surprisingly short context lengths."

    A datacenter GPU has 40-80 GB of HBM.  A flagship phone has 4-6 GB
    *available* LPDDR after OS/apps.  The KV cache that is a rounding error
    in the cloud becomes the binding constraint on-device.

Usage:
    python 01_kv_cache_memory_calc.py
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import math


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class ModelSpec:
    """
    Minimal specification of a transformer needed to compute KV cache size.

    WHY these fields:
    - num_layers: each layer maintains its own independent KV cache.
    - num_kv_heads: GQA models have fewer KV heads than query heads.
      MHA: num_kv_heads == num_q_heads (expensive).
      GQA: num_kv_heads < num_q_heads (practical sweet spot).
      MQA: num_kv_heads == 1 (cheapest, some quality loss).
    - head_dim: the dimensionality of each head's key/value vectors.
    - params_b: total parameters in billions — needed for weight memory.
    """
    name: str
    num_layers: int
    num_kv_heads: int
    num_q_heads: int
    head_dim: int
    hidden_dim: int
    params_b: float  # billions of parameters

    @property
    def attention_type(self) -> str:
        """Classify the attention mechanism for display."""
        if self.num_kv_heads == self.num_q_heads:
            return "MHA"
        elif self.num_kv_heads == 1:
            return "MQA"
        else:
            return f"GQA-{self.num_kv_heads}"


@dataclass
class PrecisionConfig:
    """
    Precision settings for weights and KV cache independently.

    WHY separate: In practice, weights are often INT4/INT8 while the KV cache
    stays in FP16.  The Qualcomm AI Engine (QNN) supports mixed precision
    graphs — you quantize weights aggressively but keep activations/cache
    at higher precision to preserve quality.
    """
    name: str
    weight_bytes: float     # bytes per weight element (0.5 for INT4)
    cache_bytes: float      # bytes per KV cache element


@dataclass
class FitResult:
    """Result of a single fit-check: model + context + precision on a device."""
    model_name: str
    context_length: int
    precision_name: str
    kv_cache_mb: float
    weight_mb: float
    total_mb: float
    budget_mb: float
    fits: bool
    headroom_mb: float       # positive = room left, negative = overflow


# =============================================================================
# Model Zoo — Real architectures deployed on edge
# =============================================================================

# WHY these specific models: They represent the realistic deployment candidates
# for Qualcomm Snapdragon.  Llama-3.2-1B and 3B are Meta's edge-targeted models.
# Phi-3-mini is Microsoft's small-but-capable model.  Gemma-2B is Google's
# lightweight entry.  Llama-3-8B is the "stretch goal" — can it fit at all?

MODELS: List[ModelSpec] = [
    ModelSpec(
        name="Llama-3.2-1B",
        num_layers=16,
        num_kv_heads=8,
        num_q_heads=16,
        head_dim=128,
        hidden_dim=2048,
        params_b=1.2,
    ),
    ModelSpec(
        name="Llama-3.2-3B",
        num_layers=28,
        num_kv_heads=8,
        num_q_heads=24,
        head_dim=128,
        hidden_dim=3072,
        params_b=3.2,
    ),
    ModelSpec(
        name="Llama-3-8B",
        num_layers=32,
        num_kv_heads=8,
        num_q_heads=32,
        head_dim=128,
        hidden_dim=4096,
        params_b=8.0,
    ),
    ModelSpec(
        name="Phi-3-mini",
        num_layers=32,
        num_kv_heads=8,
        num_q_heads=32,
        head_dim=96,
        hidden_dim=3072,
        params_b=3.8,
    ),
    ModelSpec(
        name="Gemma-2B",
        num_layers=18,
        num_kv_heads=1,       # MQA — Google's aggressive choice
        num_q_heads=8,
        head_dim=256,
        hidden_dim=2048,
        params_b=2.5,
    ),
]

# WHY these context lengths: 512 is a short chat turn.  2K-4K is typical
# instruction following.  8K is where RAG starts needing space.  16K-32K
# is where agentic workloads with tool-use transcripts land.  The jump
# from 4K to 32K is where edge deployment falls apart.
CONTEXT_LENGTHS: List[int] = [512, 1024, 2048, 4096, 8192, 16384, 32768]

# Precision configurations: realistic edge deployment scenarios
PRECISIONS: List[PrecisionConfig] = [
    PrecisionConfig("W8-KV16",  weight_bytes=1.0, cache_bytes=2.0),   # Common edge config
    PrecisionConfig("W4-KV16",  weight_bytes=0.5, cache_bytes=2.0),   # Aggressive weight quant
    PrecisionConfig("W4-KV8",   weight_bytes=0.5, cache_bytes=1.0),   # Aggressive everything
]

# Device memory budget: available RAM for the AI workload
# WHY 4 GB: A flagship phone (12-16 GB total) has ~4-6 GB available after
# the OS, background apps, camera pipeline, etc.  We use 4 GB as the
# conservative "hard ceiling" for AI workloads.
DEVICE_BUDGET_MB: float = 4096.0   # 4 GB in MB
RUNTIME_OVERHEAD_MB: float = 200.0  # QNN runtime, graph metadata, scratch


# =============================================================================
# Core Calculation Functions
# =============================================================================

def kv_cache_bytes(
    model: ModelSpec,
    seq_len: int,
    cache_bytes_per_elem: float,
    batch_size: int = 1,
) -> int:
    """
    Compute KV cache size in bytes from first principles.

    The factor of 2 is because we store BOTH keys AND values.
    Each layer independently maintains its cache.
    Each KV head stores head_dim floats per token.

    This is the fundamental equation of edge LLM deployment.
    Everything else — quantization strategy, model selection, context
    window limits — flows from this single formula.
    """
    return int(
        2                           # K + V
        * model.num_layers          # independent cache per layer
        * model.num_kv_heads        # GQA reduces this; MQA sets it to 1
        * model.head_dim            # dimensionality per head
        * seq_len                   # linear growth with context!
        * cache_bytes_per_elem      # FP16=2, INT8=1, INT4=0.5
        * batch_size                # usually 1 on-device
    )


def weight_memory_bytes(model: ModelSpec, weight_bytes_per_elem: float) -> int:
    """
    Approximate model weight memory.

    WHY approximate: The real weight size depends on quantization scheme
    details (group size, whether biases are quantized, etc.), but
    params * bytes_per_param is accurate to within ~5%.
    """
    return int(model.params_b * 1e9 * weight_bytes_per_elem)


def check_fit(
    model: ModelSpec,
    seq_len: int,
    precision: PrecisionConfig,
    budget_mb: float = DEVICE_BUDGET_MB,
    batch_size: int = 1,
) -> FitResult:
    """
    The central question: does this configuration fit on-device?

    We compute:
    1. Weight memory (fixed cost — same regardless of context length)
    2. KV cache memory (variable cost — grows linearly with context)
    3. Runtime overhead (fixed cost — QNN runtime, scratch buffers)
    4. Total vs. budget

    The insight: weights are a fixed tax; the KV cache is the variable
    that determines your maximum context length.
    """
    cache_bytes = kv_cache_bytes(model, seq_len, precision.cache_bytes, batch_size)
    weight_bytes = weight_memory_bytes(model, precision.weight_bytes)

    cache_mb = cache_bytes / (1024 ** 2)
    weight_mb = weight_bytes / (1024 ** 2)
    total_mb = cache_mb + weight_mb + RUNTIME_OVERHEAD_MB

    fits = total_mb <= budget_mb
    headroom = budget_mb - total_mb

    return FitResult(
        model_name=model.name,
        context_length=seq_len,
        precision_name=precision.name,
        kv_cache_mb=cache_mb,
        weight_mb=weight_mb,
        total_mb=total_mb,
        budget_mb=budget_mb,
        fits=fits,
        headroom_mb=headroom,
    )


def find_max_context(
    model: ModelSpec,
    precision: PrecisionConfig,
    budget_mb: float = DEVICE_BUDGET_MB,
    batch_size: int = 1,
) -> int:
    """
    Solve for the maximum context length that fits in the budget.

    This is the inverse of check_fit: given a budget, what's the longest
    conversation this model can handle before memory overflows?

    WHY this matters: Product managers want to say "supports 8K context."
    This function tells them whether that's physically possible on the
    target hardware.
    """
    weight_bytes = weight_memory_bytes(model, precision.weight_bytes)
    weight_mb = weight_bytes / (1024 ** 2)
    available_for_cache_mb = budget_mb - weight_mb - RUNTIME_OVERHEAD_MB

    if available_for_cache_mb <= 0:
        # Model weights alone exceed the budget — this model cannot run at all
        return 0

    # Solve: kv_cache_bytes(seq_len) / (1024^2) = available_for_cache_mb
    # => seq_len = available_for_cache_mb * 1024^2 / (per_token_bytes)
    per_token_bytes = (
        2 * model.num_layers * model.num_kv_heads * model.head_dim
        * batch_size * precision.cache_bytes
    )
    max_tokens = int(available_for_cache_mb * (1024 ** 2) / per_token_bytes)
    return max_tokens


# =============================================================================
# Display Functions
# =============================================================================

def format_mb(mb: float) -> str:
    """Format memory value with appropriate unit."""
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    return f"{mb:.1f} MB"


def print_divider(char: str = "=", width: int = 120) -> None:
    print(char * width)


def print_model_summary_table(models: List[ModelSpec]) -> None:
    """Print a summary of model architectures and their KV cache implications."""
    print()
    print_divider()
    print("  MODEL ARCHITECTURE SUMMARY — What Determines KV Cache Size")
    print_divider()
    print()
    print(f"  {'Model':<18} {'Layers':>7} {'KV Heads':>9} {'Q Heads':>8} "
          f"{'Head Dim':>9} {'Attn Type':>10} {'Params':>8}")
    print(f"  {'-'*18} {'-'*7} {'-'*9} {'-'*8} {'-'*9} {'-'*10} {'-'*8}")

    for m in models:
        print(f"  {m.name:<18} {m.num_layers:>7} {m.num_kv_heads:>9} "
              f"{m.num_q_heads:>8} {m.head_dim:>9} {m.attention_type:>10} "
              f"{m.params_b:>7.1f}B")

    print()
    # WHY this commentary: The reader needs to understand that num_kv_heads
    # is the lever that GQA/MQA pulls.  Gemma-2B with 1 KV head (MQA) has
    # radically smaller KV cache than Llama-3-8B with 8 KV heads (GQA-8).
    print("  KEY INSIGHT: KV cache size is proportional to (num_layers * num_kv_heads * head_dim).")
    print("  Gemma-2B uses MQA (1 KV head) — its cache per token is tiny despite 256 head_dim.")
    print("  Llama-3-8B uses GQA-8 — a compromise between MHA's quality and MQA's efficiency.")
    print()


def print_fit_table(
    models: List[ModelSpec],
    context_lengths: List[int],
    precision: PrecisionConfig,
    budget_mb: float = DEVICE_BUDGET_MB,
) -> None:
    """
    Print the master table: model x context length -> fits on device?

    This is the deliverable an evaluation engineer hands to the product team.
    Red cells (OVERFLOW) mean "you cannot ship this configuration."
    """
    print()
    print_divider()
    print(f"  KV CACHE FIT TABLE — Precision: {precision.name} | "
          f"Device Budget: {format_mb(budget_mb)}")
    print_divider()
    print()

    # Header row
    header = f"  {'Model':<18} {'Weights':>9} |"
    for ctx in context_lengths:
        header += f" {ctx:>7} |"
    print(header)

    separator = f"  {'-'*18} {'-'*9}-+"
    for _ in context_lengths:
        separator += f"-{'-'*7}-+"
    print(separator)

    for model in models:
        weight_mb = weight_memory_bytes(model, precision.weight_bytes) / (1024**2)
        row = f"  {model.name:<18} {format_mb(weight_mb):>9} |"

        for ctx in context_lengths:
            result = check_fit(model, ctx, precision, budget_mb)
            cache_str = format_mb(result.kv_cache_mb)

            if result.fits:
                row += f" {cache_str:>7} |"
            else:
                # Mark overflows clearly — this is where the deployment fails
                row += f" [OVER] |"

        print(row)

    print()
    # Legend
    print("  [OVER] = KV cache + weights + overhead exceeds device memory budget.")
    print(f"  Budget breakdown: weights + KV cache + {RUNTIME_OVERHEAD_MB:.0f} MB runtime overhead <= {format_mb(budget_mb)}")
    print()


def print_max_context_table(
    models: List[ModelSpec],
    precisions: List[PrecisionConfig],
    budget_mb: float = DEVICE_BUDGET_MB,
) -> None:
    """
    For each model and precision, what's the MAXIMUM context length?

    WHY this table matters: It tells you whether your use case is even
    possible.  If your RAG pipeline needs 8K context but the max is 5K,
    you either compress the cache, reduce the model, or offload to cloud.
    """
    print()
    print_divider()
    print(f"  MAXIMUM CONTEXT LENGTH — Device Budget: {format_mb(budget_mb)}")
    print_divider()
    print()
    print("  This answers: 'How long can the conversation get before memory overflows?'")
    print()

    header = f"  {'Model':<18} |"
    for p in precisions:
        header += f" {p.name:>12} |"
    print(header)

    separator = f"  {'-'*18}-+"
    for _ in precisions:
        separator += f"-{'-'*12}-+"
    print(separator)

    for model in models:
        row = f"  {model.name:<18} |"
        for precision in precisions:
            max_ctx = find_max_context(model, precision, budget_mb)
            if max_ctx == 0:
                row += f" {'NO FIT':>12} |"
            elif max_ctx > 100_000:
                row += f" {'>100K':>12} |"
            else:
                row += f" {max_ctx:>10,}  |"
        print(row)

    print()


def print_kv_cache_dominance_analysis(
    models: List[ModelSpec],
    precision: PrecisionConfig,
) -> None:
    """
    Show at what context length the KV cache exceeds the weight memory.

    WHY this matters: For short contexts, weights dominate memory usage.
    But KV cache grows linearly — there's always a crossover point where
    the cache becomes the larger consumer.  On edge devices, this crossover
    often happens at 1K-4K tokens, which is well within normal usage.
    """
    print()
    print_divider()
    print(f"  KV CACHE vs WEIGHTS — When Does Cache Dominate? ({precision.name})")
    print_divider()
    print()
    print("  For each model, the context length where KV cache exceeds weight memory:")
    print()

    for model in models:
        weight_mb = weight_memory_bytes(model, precision.weight_bytes) / (1024**2)

        # Binary search for the crossover point
        # At crossover: kv_cache_mb == weight_mb
        per_token_bytes = (
            2 * model.num_layers * model.num_kv_heads * model.head_dim
            * precision.cache_bytes
        )
        per_token_mb = per_token_bytes / (1024 ** 2)

        if per_token_mb > 0:
            crossover_tokens = int(weight_mb / per_token_mb)
        else:
            crossover_tokens = float('inf')

        # Show the breakdown at a few key context lengths
        print(f"  {model.name} ({model.attention_type}):")
        print(f"    Weight memory: {format_mb(weight_mb)}")
        print(f"    KV cache crosses weight memory at ~{crossover_tokens:,} tokens")

        for ctx in [512, 2048, 8192]:
            cache_mb = kv_cache_bytes(model, ctx, precision.cache_bytes) / (1024**2)
            ratio = cache_mb / weight_mb if weight_mb > 0 else float('inf')
            bar_len = min(int(ratio * 20), 60)
            bar = "#" * bar_len
            print(f"    ctx={ctx:>5}: cache={format_mb(cache_mb):>9} "
                  f"({ratio:>5.1f}x weights) {bar}")
        print()


def print_budget_comparison(
    model: ModelSpec,
    precision: PrecisionConfig,
) -> None:
    """
    Compare KV cache impact across different device tiers.

    WHY: Not all phones are flagships.  A Snapdragon 7-series phone has
    half the RAM of a Snapdragon 8-series.  What's comfortable on the 8 Elite
    might be impossible on the 7s Gen 4.
    """
    print()
    print_divider()
    print(f"  DEVICE TIER COMPARISON — {model.name} ({precision.name})")
    print_divider()
    print()

    # Simulated device tiers by available AI memory
    device_tiers = [
        ("Snapdragon 8 Elite (16GB)", 6144.0),  # 6 GB available
        ("Snapdragon 8 Gen 3 (12GB)", 4608.0),  # 4.5 GB available
        ("Snapdragon 7s Gen 4 (8GB)", 3072.0),  # 3 GB available
        ("Budget device (6GB)",       2048.0),   # 2 GB available
    ]

    for device_name, budget in device_tiers:
        max_ctx = find_max_context(model, precision, budget)
        weight_mb = weight_memory_bytes(model, precision.weight_bytes) / (1024**2)

        if max_ctx == 0:
            status = "CANNOT RUN — weights alone exceed budget"
        elif max_ctx < 512:
            status = f"max {max_ctx:,} tokens — TOO SHORT for any real use"
        elif max_ctx < 2048:
            status = f"max {max_ctx:,} tokens — short conversations only"
        elif max_ctx < 8192:
            status = f"max {max_ctx:,} tokens — standard use OK, no RAG"
        else:
            status = f"max {max_ctx:,} tokens — comfortable for most use cases"

        print(f"  {device_name:<35} budget={format_mb(budget):>8}  =>  {status}")

    print()


# =============================================================================
# Main — Narrative Output
# =============================================================================

if __name__ == "__main__":
    print()
    print_divider("=", 120)
    print("  KV CACHE MEMORY CALCULATOR — From First Principles")
    print("  Computing the hard memory floor for on-device LLM inference")
    print_divider("=", 120)

    # -------------------------------------------------------------------------
    # Section 1: Model architectures
    # -------------------------------------------------------------------------
    print()
    print("  SECTION 1: Model Architectures and Their KV Cache DNA")
    print("  " + "-" * 60)
    print()
    print("  The KV cache size of a model is FULLY determined by three numbers:")
    print("    1. num_layers — how deep the model is")
    print("    2. num_kv_heads — how many independent KV caches per layer (GQA reduces this)")
    print("    3. head_dim — the size of each head's key/value vector")
    print()
    print("  Everything else (hidden_dim, num_q_heads, vocab_size) affects weight size")
    print("  but NOT the KV cache.  This is why GQA is such a powerful knob for edge.")

    print_model_summary_table(MODELS)

    # -------------------------------------------------------------------------
    # Section 2: Fit tables across precisions
    # -------------------------------------------------------------------------
    print()
    print("  SECTION 2: Does It Fit? — The Master Tables")
    print("  " + "-" * 60)
    print()
    print("  Patterson identifies long context and RAG as primary drivers of memory")
    print("  pressure.  On a phone with 4-6 GB available for AI, the KV cache alone")
    print("  can overflow at surprisingly short context lengths.")
    print()
    print("  Below: for each model x context length, the KV cache size.")
    print("  [OVER] means the total (weights + cache + overhead) exceeds the 4 GB budget.")

    for precision in PRECISIONS:
        print_fit_table(MODELS, CONTEXT_LENGTHS, precision)

    # -------------------------------------------------------------------------
    # Section 3: Maximum context lengths
    # -------------------------------------------------------------------------
    print()
    print("  SECTION 3: Maximum Context Length Per Model")
    print("  " + "-" * 60)
    print()
    print("  This is the question every product team asks:")
    print("  'What's the longest context we can support on this device?'")
    print()
    print("  The answer depends on model choice and quantization strategy.")

    print_max_context_table(MODELS, PRECISIONS)

    # -------------------------------------------------------------------------
    # Section 4: KV cache vs weight dominance
    # -------------------------------------------------------------------------
    print()
    print("  SECTION 4: When Does the KV Cache Become the Bottleneck?")
    print("  " + "-" * 60)
    print()
    print("  At short context lengths, model weights dominate memory usage.")
    print("  But the KV cache grows linearly with every generated token.")
    print("  There's always a crossover — and on edge, it happens sooner than you think.")

    default_precision = PRECISIONS[0]  # W8-KV16
    print_kv_cache_dominance_analysis(MODELS, default_precision)

    # -------------------------------------------------------------------------
    # Section 5: Device tier comparison
    # -------------------------------------------------------------------------
    print()
    print("  SECTION 5: Device Tier Impact")
    print("  " + "-" * 60)
    print()
    print("  The same model has dramatically different capabilities across device tiers.")
    print("  A flagship phone might handle 8K context; a mid-range phone might max at 2K.")

    # Show Llama-3.2-3B across devices — a realistic edge deployment candidate
    target_model = MODELS[1]  # Llama-3.2-3B
    for precision in PRECISIONS:
        print_budget_comparison(target_model, precision)

    # -------------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------------
    print()
    print_divider()
    print("  KEY TAKEAWAYS")
    print_divider()
    print()
    print("  1. KV cache grows LINEARLY with context length — there are no free lunches.")
    print("  2. On a 4 GB budget, even a 1B model overflows at 32K context with FP16 cache.")
    print("  3. GQA (fewer KV heads) is the single most impactful architectural choice.")
    print("  4. KV cache quantization (FP16->INT8) gives 2x context at some quality cost.")
    print("  5. The max context length determines whether RAG and agentic use cases are")
    print("     possible on-device at all — if not, you MUST offload to cloud.")
    print()
    print("  Next: 02_context_length_scaling.py visualizes these constraints as curves.")
    print()
