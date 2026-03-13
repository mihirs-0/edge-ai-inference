"""
01_bandwidth_bottleneck.py — The Bandwidth Wall on Edge Devices

=== THE SINGLE MOST IMPORTANT CONSTRAINT FOR ON-DEVICE LLM INFERENCE ===

During autoregressive decode, every token generation requires reading the ENTIRE
model weights once. This is because each new token depends on a matrix-vector
multiply (not matrix-matrix), so there's almost no arithmetic intensity — the
operation is purely memory-bandwidth-bound.

The formula is brutally simple:

    theoretical_max_tok_per_sec = memory_bandwidth / bytes_per_token_generation

Where bytes_per_token_generation ≈ model_size_in_bytes (you read all weights once
per token). There's also KV cache reads, but weights dominate for large models.

On a datacenter GPU with HBM3E at 3.35 TB/s, a 7B INT4 model (~3.5 GB) gives:
    3350 / 3.5 ≈ 957 tok/s theoretical max

On a phone with LPDDR5 at 51.2 GB/s, that same model gives:
    51.2 / 3.5 ≈ 14.6 tok/s theoretical max

That's a 65x gap. And "theoretical max" means 100% bandwidth utilization, which
NEVER happens in practice. Real utilization is 60-80% on well-optimized systems.

This is the single most important number for Qualcomm. If theoretical max is
15 tok/s and we're measuring 8, there's ~47% bandwidth utilization — that's the
optimization target. Every percentage point of bandwidth utilization recovered
translates directly to more tokens per second for the user.

This script computes comprehensive tables across model sizes, quantization levels,
and memory technologies to make the bandwidth wall viscerally concrete.

Author: Mihir (Qualcomm interview portfolio)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import math


# =============================================================================
# DATA MODELS — Type-safe representations of hardware and model configs
# =============================================================================

@dataclass
class MemorySpec:
    """Specification for a memory technology.

    Why a dataclass? Because memory specs are pure data with no behavior.
    We want type safety and clear documentation of what each field means.
    """
    name: str
    bandwidth_gb_s: float        # Peak theoretical bandwidth in GB/s
    capacity_gb: float           # Typical capacity available for model weights
    typical_utilization: float   # What fraction of peak bandwidth is achievable
    description: str             # Human-readable context

@dataclass
class ModelConfig:
    """Configuration for an LLM at a specific quantization level.

    The key insight: model_size_bytes is what determines decode throughput,
    NOT parameter count alone. A 7B model at INT4 is ~3.5 GB, but at FP16
    it's ~14 GB — same model, 4x different bandwidth requirement.
    """
    name: str
    param_count_billions: float
    quantization: str               # e.g., "INT4", "INT8", "FP16"
    bytes_per_param: float          # How many bytes each parameter occupies
    model_size_gb: float = 0.0     # Computed: param_count * bytes_per_param

    # KV cache overhead per token (bytes). This is in ADDITION to weight reads.
    # For a typical 32-layer, 32-head model with head_dim=128:
    #   KV per layer per token = 2 * num_heads * head_dim * dtype_bytes
    # At FP16 with GQA this shrinks significantly.
    kv_bytes_per_token_per_layer: float = 0.0
    num_layers: int = 0

    def __post_init__(self):
        """Compute derived fields after initialization.

        Why post_init? Because model_size_gb is deterministic from param_count
        and bytes_per_param — we don't want callers to specify it manually and
        risk inconsistency.
        """
        self.model_size_gb = (self.param_count_billions * 1e9 * self.bytes_per_param) / (1024**3)


@dataclass
class BandwidthAnalysis:
    """Results of bandwidth bottleneck analysis for one model+memory combo.

    Separating results into their own dataclass makes it easy to sort, filter,
    and display results without re-computing anything.
    """
    model_name: str
    memory_name: str
    model_size_gb: float
    bandwidth_gb_s: float
    theoretical_max_tok_s: float
    realistic_tok_s: float          # With utilization factor applied
    utilization_factor: float
    fits_in_memory: bool
    bottleneck_ratio: float         # How many x slower than "fast enough" (30 tok/s)


# =============================================================================
# HARDWARE DEFINITIONS — Real-world memory specifications
# =============================================================================

def get_memory_specs() -> List[MemorySpec]:
    """Define the memory technologies we're comparing.

    Why these specific numbers?
    - LPDDR5 @ 51.2 GB/s: Snapdragon 8 Gen 3 / 8 Elite peak bandwidth
      (4x 16-bit channels at 4267 MHz = 4 * 2 * 4.267 = ~34 GB/s per channel...
       but the SoC has multiple channels. Real peak ~51.2 GB/s.)
    - LPDDR5X @ 68 GB/s: Next-gen mobile DRAM, already in some flagships
    - HBM3 @ 2 TB/s: NVIDIA A100/H100 class
    - HBM3E @ 3.35 TB/s: NVIDIA B200 / GB200 class

    The gap between mobile (51-68 GB/s) and datacenter (2000-3350 GB/s) is
    roughly 40-50x. This is THE fundamental constraint.
    """
    return [
        MemorySpec(
            name="LPDDR5 (Mobile)",
            bandwidth_gb_s=51.2,
            capacity_gb=12.0,     # Typical flagship phone: 12 GB shared with OS
            typical_utilization=0.65,  # Mobile memory controllers are less optimized
            description="Snapdragon 8 Gen 3 / 8 Elite class"
        ),
        MemorySpec(
            name="LPDDR5X (Mobile+)",
            bandwidth_gb_s=68.0,
            capacity_gb=16.0,     # High-end flagships moving to 16 GB
            typical_utilization=0.70,
            description="Next-gen mobile flagships"
        ),
        MemorySpec(
            name="HBM3 (Datacenter)",
            bandwidth_gb_s=2000.0,
            capacity_gb=80.0,     # A100 80GB
            typical_utilization=0.80,
            description="NVIDIA A100 class"
        ),
        MemorySpec(
            name="HBM3E (Datacenter)",
            bandwidth_gb_s=3350.0,
            capacity_gb=192.0,    # B200
            typical_utilization=0.82,
            description="NVIDIA B200 / GB200 class"
        ),
    ]


def get_model_configs() -> List[ModelConfig]:
    """Define model configurations across sizes and quantization levels.

    Why these specific models?
    - 1B: Smallest practical model (Llama 3.2 1B). Should run well on phone.
    - 3B: Sweet spot for mobile (Llama 3.2 3B). Fits in LPDDR5 at INT4.
    - 7B: Aspirational for mobile. Barely fits at INT4 on 12 GB phones.
    - 13B: Does NOT fit in mobile DRAM at any quantization. Needs flash tiering.

    Why INT4, INT8, FP16?
    - INT4: Minimum viable quality. ~3-5% accuracy loss on most benchmarks.
    - INT8: Good balance. ~1-2% accuracy loss.
    - FP16: Full precision baseline. Usually too large for mobile.

    The bytes_per_param values:
    - INT4 = 0.5 bytes (4 bits)
    - INT8 = 1.0 bytes (8 bits)
    - FP16 = 2.0 bytes (16 bits)

    Note: Real INT4 has overhead (scales, zeros) so effective is ~0.56 bytes/param
    for group-quantized INT4. We use 0.5625 (4.5 bits) as a realistic estimate.
    """
    configs = []

    # Model architectures: (name, params_B, num_layers, kv_bytes_per_tok_per_layer_fp16)
    # KV cache per token per layer at FP16:
    #   = 2 (K+V) * num_kv_heads * head_dim * 2 (FP16 bytes)
    # With GQA (grouped query attention), num_kv_heads < num_attn_heads
    architectures = [
        ("Llama-1B",  1.0,  16, 2 * 8 * 128 * 2),     # 8 KV heads, dim 128
        ("Llama-3B",  3.0,  28, 2 * 8 * 128 * 2),     # 8 KV heads, dim 128
        ("Llama-7B",  7.0,  32, 2 * 8 * 128 * 2),     # 8 KV heads (GQA), dim 128
        ("Llama-13B", 13.0, 40, 2 * 16 * 128 * 2),    # 16 KV heads, dim 128
    ]

    # Quantization options: (name, bytes_per_param)
    quantizations = [
        ("INT4",  0.5625),   # 4.5 effective bits with group quantization overhead
        ("INT8",  1.0),
        ("FP16",  2.0),
    ]

    for arch_name, params, n_layers, kv_bytes in architectures:
        for q_name, q_bytes in quantizations:
            # KV cache quantization: typically stays at higher precision than weights
            # INT4 weights might still use INT8 KV cache
            kv_scale = 1.0 if q_name == "FP16" else 0.5  # KV at FP16 or INT8
            configs.append(ModelConfig(
                name=f"{arch_name}",
                param_count_billions=params,
                quantization=q_name,
                bytes_per_param=q_bytes,
                kv_bytes_per_token_per_layer=kv_bytes * kv_scale,
                num_layers=n_layers,
            ))

    return configs


# =============================================================================
# CORE ANALYSIS — The bandwidth bottleneck calculation
# =============================================================================

def compute_bandwidth_bottleneck(
    model: ModelConfig,
    memory: MemorySpec,
    sequence_length: int = 512,
    target_tok_s: float = 30.0,
) -> BandwidthAnalysis:
    """Compute the theoretical and realistic tokens/second for a model+memory combo.

    The math is deceptively simple:

    1. Per-token memory reads = model_weights + KV_cache_reads
       - model_weights: read ALL weights once per token (matmul is bandwidth-bound)
       - KV_cache_reads: read all cached K,V for attention (grows with seq length)

    2. theoretical_tok_s = bandwidth / bytes_per_token

    3. realistic_tok_s = theoretical * utilization_factor

    The "utilization_factor" captures:
    - Memory controller overhead (bank conflicts, refresh cycles)
    - Software overhead (kernel launch, scheduling)
    - Cache inefficiency (not all reads are sequential)
    - Compute overhead (even though we're bandwidth-bound, there IS some compute)

    Why is this the most important calculation for Qualcomm?
    Because it sets the CEILING. No amount of software optimization can exceed
    the theoretical max. If theoretical max is 15 tok/s, the best you can ever
    do is 15 tok/s. Period. The only ways to go faster are:
    1. More bandwidth (hardware upgrade)
    2. Fewer bytes per token (better quantization)
    3. Speculative decoding (amortize reads over multiple tokens)
    """
    # Total bytes read per token generation
    weight_bytes = model.model_size_gb * (1024**3)  # Convert GB to bytes

    # KV cache reads per token: for each layer, read all cached K,V
    # This grows linearly with sequence length — another bottleneck for long contexts
    kv_bytes_per_token = model.kv_bytes_per_token_per_layer * model.num_layers * sequence_length

    total_bytes_per_token = weight_bytes + kv_bytes_per_token
    total_gb_per_token = total_bytes_per_token / (1024**3)

    # Theoretical maximum: assume 100% bandwidth utilization
    theoretical_max = memory.bandwidth_gb_s / total_gb_per_token

    # Realistic: apply utilization factor
    realistic = theoretical_max * memory.typical_utilization

    # Does this model fit in memory?
    # On mobile, we need ~4 GB for OS/apps, so available = capacity - 4
    available_gb = memory.capacity_gb - (4.0 if "Mobile" in memory.name else 0.0)
    fits = model.model_size_gb <= available_gb

    # How far are we from the target speed?
    bottleneck_ratio = target_tok_s / realistic if realistic > 0 else float('inf')

    return BandwidthAnalysis(
        model_name=f"{model.name} {model.quantization}",
        memory_name=memory.name,
        model_size_gb=model.model_size_gb,
        bandwidth_gb_s=memory.bandwidth_gb_s,
        theoretical_max_tok_s=theoretical_max,
        realistic_tok_s=realistic,
        utilization_factor=memory.typical_utilization,
        fits_in_memory=fits,
        bottleneck_ratio=bottleneck_ratio,
    )


def compute_efficiency_gap(
    model: ModelConfig,
    memory: MemorySpec,
    measured_tok_s: float,
) -> Dict[str, float]:
    """Given a "measured" tok/s, compute the efficiency gap.

    This is the single most important number for Qualcomm.
    If theoretical max is 15 tok/s and we're measuring 8, there's 47% bandwidth
    utilization — that's the optimization target.

    Every point of utilization we recover is directly visible to the end user
    as faster token generation. This is what the benchmarking role exists to
    measure, track, and improve.
    """
    weight_bytes = model.model_size_gb  # Already in GB
    theoretical_max = memory.bandwidth_gb_s / weight_bytes

    utilization = measured_tok_s / theoretical_max if theoretical_max > 0 else 0.0
    gap = theoretical_max - measured_tok_s

    return {
        "theoretical_max_tok_s": theoretical_max,
        "measured_tok_s": measured_tok_s,
        "bandwidth_utilization_pct": utilization * 100,
        "gap_tok_s": gap,
        "gap_pct": (1 - utilization) * 100,
    }


# =============================================================================
# DISPLAY — Making the numbers tell a story
# =============================================================================

def print_separator(char: str = "=", width: int = 100):
    print(char * width)


def print_main_analysis(analyses: List[BandwidthAnalysis]):
    """Print the comprehensive bandwidth bottleneck table.

    Why print tables instead of just returning data? Because this is a portfolio
    piece. The narrative output IS the deliverable — it demonstrates understanding
    of the problem space to an interviewer who will read the terminal output.
    """
    print_separator()
    print("BANDWIDTH BOTTLENECK ANALYSIS: Edge (LPDDR5) vs Datacenter (HBM3E)")
    print_separator()
    print()
    print("Formula: theoretical_max_tok/s = memory_bandwidth / model_size")
    print("         realistic_tok/s = theoretical_max * utilization_factor")
    print()
    print("This sets an ABSOLUTE CEILING on decode throughput. No software")
    print("optimization can exceed this — only hardware or quantization changes.")
    print()

    # Group by memory type for clear comparison
    memory_groups: Dict[str, List[BandwidthAnalysis]] = {}
    for a in analyses:
        if a.memory_name not in memory_groups:
            memory_groups[a.memory_name] = []
        memory_groups[a.memory_name].append(a)

    for mem_name, group in memory_groups.items():
        print_separator("-", 100)
        print(f"  Memory: {mem_name} ({group[0].bandwidth_gb_s:.1f} GB/s)")
        print_separator("-", 100)

        header = f"{'Model':<22} {'Size(GB)':>9} {'Theor.Max':>10} {'Realistic':>10} {'Fits?':>6} {'vs 30tok/s':>11}"
        print(header)
        print("-" * len(header))

        for a in group:
            fits_str = "YES" if a.fits_in_memory else "NO"
            ratio_str = f"{a.bottleneck_ratio:.1f}x slow" if a.bottleneck_ratio > 1.0 else "OK"

            # Color-code by feasibility (using text markers since no ANSI in portfolio)
            status = ""
            if not a.fits_in_memory:
                status = " [!OOM]"
            elif a.realistic_tok_s < 5:
                status = " [TOO SLOW]"
            elif a.realistic_tok_s < 15:
                status = " [MARGINAL]"
            elif a.realistic_tok_s < 30:
                status = " [USABLE]"
            else:
                status = " [FAST]"

            print(f"{a.model_name:<22} {a.model_size_gb:>8.2f}  "
                  f"{a.theoretical_max_tok_s:>9.1f}  {a.realistic_tok_s:>9.1f}  "
                  f"{fits_str:>5}  {ratio_str:>10}{status}")

        print()


def print_efficiency_gap_analysis():
    """Show what bandwidth utilization means in practice.

    This is the single most important number for Qualcomm.
    If theoretical max is 15 tok/s and we're measuring 8, there's ~47%
    bandwidth utilization — that's the optimization target.
    """
    print_separator()
    print("EFFICIENCY GAP ANALYSIS: Where Are We Losing Bandwidth?")
    print_separator()
    print()
    print("Scenario: Llama-7B INT4 on Snapdragon 8 Gen 3 (LPDDR5, 51.2 GB/s)")
    print()

    model = ModelConfig(
        name="Llama-7B",
        param_count_billions=7.0,
        quantization="INT4",
        bytes_per_param=0.5625,
        num_layers=32,
        kv_bytes_per_token_per_layer=2 * 8 * 128 * 1,  # INT8 KV cache
    )
    memory = MemorySpec(
        name="LPDDR5",
        bandwidth_gb_s=51.2,
        capacity_gb=12.0,
        typical_utilization=0.65,
        description="Snapdragon 8 Gen 3"
    )

    # Simulate "measured" values at different optimization levels
    # These represent what you might see at different stages of optimization
    scenarios = [
        ("Naive implementation (no optimization)",      4.2),
        ("Basic kernel optimization",                   6.5),
        ("Fused attention + weight prefetch",           8.0),
        ("Full pipeline: fused ops + memory planning",  9.5),
        ("Theoretical limit (65% utilization)",         None),  # Will compute
    ]

    theoretical_max = memory.bandwidth_gb_s / model.model_size_gb
    realistic_max = theoretical_max * memory.typical_utilization

    print(f"  Model size:        {model.model_size_gb:.2f} GB")
    print(f"  Memory bandwidth:  {memory.bandwidth_gb_s:.1f} GB/s")
    print(f"  Theoretical max:   {theoretical_max:.1f} tok/s (100% utilization)")
    print(f"  Realistic ceiling: {realistic_max:.1f} tok/s ({memory.typical_utilization*100:.0f}% utilization)")
    print()

    print(f"  {'Optimization Level':<48} {'tok/s':>7} {'Util%':>7} {'Gap':>7}")
    print(f"  {'-'*48} {'-'*7} {'-'*7} {'-'*7}")

    for name, measured in scenarios:
        if measured is None:
            measured = realistic_max
        util_pct = (measured / theoretical_max) * 100
        gap = theoretical_max - measured
        print(f"  {name:<48} {measured:>6.1f}  {util_pct:>5.1f}%  {gap:>6.1f}")

    print()
    print("  KEY INSIGHT: Going from 4.2 to 9.5 tok/s is a 2.3x speedup,")
    print("  but we're STILL only at ~60% bandwidth utilization. The last 40%")
    print("  is where diminishing returns set in — memory controller limitations,")
    print("  DRAM refresh cycles, and fundamental protocol overhead.")
    print()
    print("  This is the single most important number for Qualcomm. If theoretical")
    print("  max is 15 tok/s and we're measuring 8, there's ~47% bandwidth")
    print("  utilization — that's the optimization target.")
    print()


def print_edge_vs_datacenter_comparison():
    """Show the stark gap between edge and datacenter for the same model.

    Why this comparison matters: It's not that edge is "bad" — it's that the
    constraints are fundamentally different. Datacenter optimizes for THROUGHPUT
    (tokens per second per dollar). Edge optimizes for LATENCY at fixed power
    (tokens per second per watt, under thermal constraints).
    """
    print_separator()
    print("EDGE vs DATACENTER: Same Model, Different Universe")
    print_separator()
    print()

    # Compare Llama-7B INT4 on each platform
    model_size_gb = 7.0 * 1e9 * 0.5625 / (1024**3)  # ~3.67 GB

    comparisons = [
        ("LPDDR5 (Phone)",     51.2,   0.65),
        ("LPDDR5X (Phone+)",   68.0,   0.70),
        ("HBM3 (A100)",        2000.0, 0.80),
        ("HBM3E (B200)",       3350.0, 0.82),
    ]

    print(f"  Model: Llama-7B INT4 ({model_size_gb:.2f} GB)")
    print()
    print(f"  {'Platform':<22} {'BW (GB/s)':>10} {'Theor.Max':>10} {'Realistic':>10} {'Ratio':>8}")
    print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")

    baseline_realistic = None
    for name, bw, util in comparisons:
        theor = bw / model_size_gb
        real = theor * util
        if baseline_realistic is None:
            baseline_realistic = real
            ratio_str = "1.0x"
        else:
            ratio_str = f"{real/baseline_realistic:.0f}x"
        print(f"  {name:<22} {bw:>9.1f}  {theor:>9.1f}  {real:>9.1f}  {ratio_str:>7}")

    print()
    print("  The datacenter has 40-65x more bandwidth. This isn't a software problem")
    print("  — it's physics. The phone's memory bus is physically narrower and runs")
    print("  at lower voltage. Qualcomm's job is to close this gap through:")
    print("    1. Better quantization (fewer bytes to read)")
    print("    2. Speculative decoding (amortize reads over multiple tokens)")
    print("    3. NPU memory hierarchy (on-chip SRAM to reduce DRAM reads)")
    print("    4. Operator fusion (reduce intermediate DRAM round-trips)")
    print()


def print_quantization_impact():
    """Show how quantization is the primary lever for edge inference speed.

    On datacenter, quantization is about fitting bigger batches or bigger models.
    On edge, quantization is about BASIC VIABILITY — the difference between
    "runs at usable speed" and "doesn't run at all."
    """
    print_separator()
    print("QUANTIZATION AS THE PRIMARY LEVER")
    print_separator()
    print()
    print("On datacenter, quantization improves throughput. On edge, it determines VIABILITY.")
    print()

    memory_bw = 51.2  # LPDDR5
    memory_cap = 8.0   # Available after OS (~12 GB total, 4 GB for OS)

    print(f"  Platform: LPDDR5, 51.2 GB/s, ~8 GB available for model")
    print()
    print(f"  {'Model':<12} {'Quant':<6} {'Size(GB)':>9} {'Fits?':>6} {'Theor.Max':>10} {'Verdict':>20}")
    print(f"  {'-'*12} {'-'*6} {'-'*9} {'-'*6} {'-'*10} {'-'*20}")

    models = [
        ("Llama-3B",  3.0),
        ("Llama-7B",  7.0),
        ("Llama-13B", 13.0),
    ]

    quants = [
        ("INT4", 0.5625),
        ("INT8", 1.0),
        ("FP16", 2.0),
    ]

    for model_name, params in models:
        for q_name, q_bytes in quants:
            size_gb = params * 1e9 * q_bytes / (1024**3)
            fits = size_gb <= memory_cap
            theor_max = memory_bw / size_gb if fits else 0.0

            if not fits:
                verdict = "IMPOSSIBLE (OOM)"
            elif theor_max < 5:
                verdict = "Impractical"
            elif theor_max < 15:
                verdict = "Marginal"
            elif theor_max < 30:
                verdict = "Usable"
            else:
                verdict = "Excellent"

            fits_str = "YES" if fits else "NO"
            theor_str = f"{theor_max:.1f}" if fits else "N/A"

            print(f"  {model_name:<12} {q_name:<6} {size_gb:>8.2f}  {fits_str:>5}  {theor_str:>9}  {verdict:>19}")
        print()  # Blank line between model groups

    print("  KEY INSIGHT: INT4 quantization isn't optional on edge — it's mandatory.")
    print("  Without it, even a 7B model can't fit in memory, let alone run fast enough.")
    print("  This is why Qualcomm's AI Engine emphasizes INT4/INT8 support on the NPU.")
    print()


def print_kv_cache_bandwidth_impact():
    """Show how KV cache reads compound the bandwidth problem at long contexts.

    Most bandwidth analyses only count weight reads. But KV cache reads grow
    linearly with sequence length, and at long contexts they can rival or
    exceed weight reads for smaller models.
    """
    print_separator()
    print("KV CACHE: The Hidden Bandwidth Tax at Long Contexts")
    print_separator()
    print()
    print("Weight reads are constant per token, but KV cache reads GROW with context length.")
    print("At long contexts, KV cache can dominate bandwidth for smaller models.")
    print()

    # Llama-7B INT4 with INT8 KV cache
    weight_size_gb = 7.0 * 1e9 * 0.5625 / (1024**3)
    # KV per layer per token: 2 * 8 * 128 * 1 byte (INT8) = 2048 bytes
    kv_per_token_per_layer = 2 * 8 * 128 * 1
    num_layers = 32
    kv_per_token_total = kv_per_token_per_layer * num_layers  # bytes

    bandwidth = 51.2  # GB/s

    print(f"  Model: Llama-7B INT4, KV cache INT8")
    print(f"  Weight size: {weight_size_gb:.2f} GB (constant per token)")
    print(f"  KV per token per layer: {kv_per_token_per_layer} bytes")
    print(f"  KV total (all layers): {kv_per_token_total/1024:.1f} KB per cached token")
    print()

    print(f"  {'Seq Len':>8} {'Weights(GB)':>12} {'KV Read(GB)':>12} {'Total(GB)':>10} {'Theor tok/s':>12} {'KV Overhead':>12}")
    print(f"  {'-'*8} {'-'*12} {'-'*12} {'-'*10} {'-'*12} {'-'*12}")

    for seq_len in [128, 256, 512, 1024, 2048, 4096]:
        kv_read_gb = (kv_per_token_total * seq_len) / (1024**3)
        total_gb = weight_size_gb + kv_read_gb
        theor_tok_s = bandwidth / total_gb
        kv_overhead_pct = (kv_read_gb / total_gb) * 100

        print(f"  {seq_len:>8} {weight_size_gb:>11.2f}  {kv_read_gb:>11.3f}  "
              f"{total_gb:>9.3f}  {theor_tok_s:>11.1f}  {kv_overhead_pct:>10.1f}%")

    print()
    print("  At 4096 tokens, KV cache reads add ~5% overhead for 7B model.")
    print("  For smaller models (1B), this percentage is much higher.")
    print("  This is why KV cache quantization and sliding window attention matter on edge.")
    print()


# =============================================================================
# MAIN — Run the complete analysis
# =============================================================================

def main():
    """Run the complete bandwidth bottleneck analysis.

    The narrative flow:
    1. Show the raw numbers across all combos (comprehensive table)
    2. Show the efficiency gap (where optimization effort goes)
    3. Show edge vs datacenter (the scale of the problem)
    4. Show quantization as the primary lever
    5. Show KV cache as a hidden bandwidth tax
    """
    print()
    print("=" * 100)
    print("  BANDWIDTH BOTTLENECK ANALYSIS FOR ON-DEVICE LLM INFERENCE")
    print("  The #1 constraint for Qualcomm's AI Engine team")
    print("=" * 100)
    print()
    print("During autoregressive decode, every token requires reading ALL model weights.")
    print("This makes decode purely memory-bandwidth-bound. The theoretical maximum")
    print("tokens/second is simply: bandwidth / model_size. Everything else is overhead.")
    print()

    # 1. Comprehensive analysis across all model+memory combos
    memories = get_memory_specs()
    models = get_model_configs()

    analyses: List[BandwidthAnalysis] = []
    for memory in memories:
        for model in models:
            analysis = compute_bandwidth_bottleneck(model, memory)
            analyses.append(analysis)

    print_main_analysis(analyses)

    # 2. Efficiency gap deep-dive
    print_efficiency_gap_analysis()

    # 3. Edge vs datacenter comparison
    print_edge_vs_datacenter_comparison()

    # 4. Quantization as the primary lever
    print_quantization_impact()

    # 5. KV cache bandwidth impact
    print_kv_cache_bandwidth_impact()

    # Final summary
    print_separator()
    print("SUMMARY: What This Means for the Benchmarking Role")
    print_separator()
    print()
    print("1. BANDWIDTH IS THE CEILING: No software trick can exceed theoretical max tok/s.")
    print("   The benchmarking framework must compute and display this ceiling for every test.")
    print()
    print("2. UTILIZATION IS THE METRIC: The gap between theoretical and measured tok/s")
    print("   is the optimization opportunity. Tracking this over time reveals whether")
    print("   software updates are actually improving hardware utilization.")
    print()
    print("3. QUANTIZATION IS NON-NEGOTIABLE: On edge, INT4 isn't a nice-to-have —")
    print("   it's the difference between 'works' and 'doesn't fit in memory.'")
    print("   The benchmarking framework must test quality/speed tradeoffs at each level.")
    print()
    print("4. CONTEXT LENGTH MATTERS: KV cache bandwidth grows linearly with context.")
    print("   Benchmarks must test at MULTIPLE context lengths, not just short prompts.")
    print()
    print("5. EDGE vs DATACENTER IS 40-65x: This isn't a gap that closes with software.")
    print("   Edge inference is a fundamentally different optimization problem.")
    print()


if __name__ == "__main__":
    main()
