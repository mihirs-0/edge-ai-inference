#!/usr/bin/env python3
"""
01_expert_memory_calc.py
========================
Calculate Mixture-of-Experts memory requirements: total params vs active
params per token on edge devices.

WHY THIS FILE EXISTS
--------------------
MoE models are deceptive.  A "47B parameter" Mixtral 8x7B model only activates
~13B parameters per token -- so its compute cost resembles a 13B dense model.
But its MEMORY cost is that of a 47B model, because every expert must be
resident (or at least loadable) to handle any routing decision.

Patterson et al. nail this:
    "MoE allows model size to grow significantly... While helping training,
     MoE exacerbates inference by expanding memory."

On edge devices with 6-12 GB LPDDR, this distinction between "parameters in
memory" and "parameters used per token" is the single most important thing
to understand about MoE deployment.

MAPPING TO QUALCOMM EDGE INFERENCE
-----------------------------------
On Snapdragon 8 Gen 3 (12 GB LPDDR5X @ 4200 MHz), the available memory for
AI workloads is roughly 4-6 GB after the OS and apps take their share.  That
means even a 4-bit quantized Mixtral (47B / 2 = ~23.5 GB at INT4... still
way too large) cannot fit.  You need either:
  1. A smaller MoE designed for edge (e.g., 8x1.5B = ~12B total, ~3B active)
  2. Expert offloading from flash storage (see script 02)
  3. Expert pruning / distillation (reducing the number of experts post-training)

This script quantifies exactly where those boundaries lie.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Patterson: "MoE allows model size to grow significantly... While helping
# training, MoE exacerbates inference by expanding memory."
#
# This is the core tension. MoE gives you more parameters (better quality)
# at the same compute cost -- but edge inference is MEMORY-limited, not
# compute-limited. So MoE's advantage becomes its liability.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# MoE Configuration
# ---------------------------------------------------------------------------

@dataclass
class MoEConfig:
    """Configuration for an MoE model's memory analysis.

    WHY separate shared_params_b?  In real MoE architectures (Mixtral, Switch
    Transformer, etc.), the embedding layer, attention layers, and layer norms
    are SHARED across all experts.  Only the FFN (feed-forward network) layers
    are replicated per expert.  The shared params represent a fixed memory
    floor -- you pay this cost regardless of how many experts you activate.

    WHY track expert_count and top_k separately?  Because expert_count
    determines MEMORY cost (all experts must be stored) while top_k determines
    COMPUTE cost (only top_k experts run per token).  This is the fundamental
    MoE tradeoff.
    """
    name: str
    total_params_b: float          # Total parameters in billions (all experts + shared)
    shared_params_b: float         # Shared parameters (attention, embeddings, LN)
    expert_count: int              # Number of experts (e.g., 8 for Mixtral)
    top_k: int                     # Number of experts activated per token
    hidden_dim: int                # Model hidden dimension
    ffn_dim: int                   # Expert FFN intermediate dimension
    num_layers: int                # Number of transformer layers

    @property
    def expert_params_b(self) -> float:
        """Total parameters across ALL experts (not shared)."""
        return self.total_params_b - self.shared_params_b

    @property
    def single_expert_params_b(self) -> float:
        """Parameters in a single expert."""
        # WHY divide by (expert_count * num_layers)?  Because each layer has
        # its own set of experts.  The "expert params" are distributed across
        # all layers, and within each layer, across all experts.
        return self.expert_params_b / self.expert_count

    @property
    def active_params_b(self) -> float:
        """Parameters activated per token: shared + top_k experts.

        This is the KEY number for understanding compute cost.
        A Mixtral 8x7B activates ~13B out of 47B per token.
        """
        active_expert_params = self.single_expert_params_b * self.top_k
        return self.shared_params_b + active_expert_params

    @property
    def activation_ratio(self) -> float:
        """Fraction of parameters used per token."""
        return self.active_params_b / self.total_params_b


@dataclass
class DeviceMemory:
    """Edge device memory specification.

    WHY track usable_gb separately from total_gb?  On a phone with 12 GB
    LPDDR5X, the OS, compositor, background apps, and system services consume
    4-6 GB.  The AI runtime gets whatever is left -- which is significantly
    less than the headline number.  Marketing says "12 GB"; reality says
    "maybe 6 GB for your model."
    """
    name: str
    total_gb: float
    usable_gb: float              # After OS, apps, framework overhead
    bandwidth_gbps: float         # Memory bandwidth in GB/s
    flash_bandwidth_gbps: float   # Flash/UFS read bandwidth in GB/s (for offloading)


@dataclass
class PrecisionConfig:
    """Quantization precision for memory calculations.

    WHY bytes_per_param as a float?  Because some quantization schemes use
    sub-byte precision (e.g., 4-bit = 0.5 bytes/param) and some have overhead
    (e.g., GPTQ groups add ~0.02 bytes/param for scales and zeros).
    """
    name: str
    bytes_per_param: float
    description: str


# ---------------------------------------------------------------------------
# Real-ish MoE configurations
# ---------------------------------------------------------------------------

# WHY these specific models?  They represent the spectrum of MoE deployment:
# - Mixtral 8x7B: the canonical open MoE, way too big for phones
# - Hypothetical 8x3B: a mid-range MoE that's still borderline for edge
# - Edge-targeted MoEs: what you'd actually design for mobile deployment

MOE_CONFIGS: List[MoEConfig] = [
    MoEConfig(
        name="Mixtral 8x7B",
        total_params_b=46.7,
        shared_params_b=12.9,   # Attention + embeddings + LN across 32 layers
        expert_count=8,
        top_k=2,
        hidden_dim=4096,
        ffn_dim=14336,
        num_layers=32,
    ),
    MoEConfig(
        name="Hypothetical 8x3B",
        total_params_b=24.0,
        shared_params_b=6.0,
        expert_count=8,
        top_k=2,
        hidden_dim=2560,
        ffn_dim=6912,
        num_layers=24,
    ),
    MoEConfig(
        name="Edge MoE 8x1.5B",
        total_params_b=12.0,
        shared_params_b=3.0,
        expert_count=8,
        top_k=2,
        hidden_dim=2048,
        ffn_dim=5504,
        num_layers=16,
    ),
    MoEConfig(
        name="Tiny Edge MoE 4x0.5B",
        total_params_b=2.0,
        shared_params_b=0.5,
        expert_count=4,
        top_k=1,
        hidden_dim=1024,
        ffn_dim=2816,
        num_layers=12,
    ),
    MoEConfig(
        name="Micro MoE 4x0.25B",
        total_params_b=1.0,
        shared_params_b=0.25,
        expert_count=4,
        top_k=1,
        hidden_dim=768,
        ffn_dim=2048,
        num_layers=8,
    ),
]


DEVICE_SPECS: List[DeviceMemory] = [
    DeviceMemory(
        name="Snapdragon 8 Gen 3 (Flagship Phone)",
        total_gb=12.0, usable_gb=6.0,
        bandwidth_gbps=51.2,         # LPDDR5X @ 4200 MHz, 16-bit bus
        flash_bandwidth_gbps=1.8,    # UFS 4.0 sequential read
    ),
    DeviceMemory(
        name="Snapdragon 7+ Gen 2 (Mid-Range Phone)",
        total_gb=8.0, usable_gb=4.0,
        bandwidth_gbps=34.1,
        flash_bandwidth_gbps=1.5,
    ),
    DeviceMemory(
        name="Qualcomm QCS8550 (Edge IoT)",
        total_gb=16.0, usable_gb=12.0,
        bandwidth_gbps=51.2,
        flash_bandwidth_gbps=2.0,
    ),
    DeviceMemory(
        name="Snapdragon 6 Gen 1 (Budget Phone)",
        total_gb=6.0, usable_gb=3.0,
        bandwidth_gbps=25.6,
        flash_bandwidth_gbps=1.0,
    ),
]


PRECISIONS: List[PrecisionConfig] = [
    PrecisionConfig("FP32", 4.0, "Full precision (baseline, never used on edge)"),
    PrecisionConfig("FP16/BF16", 2.0, "Half precision (common training format)"),
    PrecisionConfig("INT8", 1.0, "8-bit quantization (good quality, 2x compression)"),
    PrecisionConfig("INT4", 0.5, "4-bit quantization (some quality loss, 4x compression)"),
    PrecisionConfig("INT4+GPTQ", 0.5625, "4-bit with group quantization overhead (~12.5% extra)"),
    PrecisionConfig("INT3", 0.375, "3-bit (aggressive, significant quality loss)"),
]


# ---------------------------------------------------------------------------
# Memory calculation engine
# ---------------------------------------------------------------------------

@dataclass
class MemoryAnalysis:
    """Result of memory analysis for a specific MoE + device + precision combo.

    WHY track fits_in_dram and needs_offloading separately?  Because there's
    a critical middle ground: a model that FITS in DRAM but leaves no room
    for KV cache or activations.  In that case, it "fits" but can't actually
    run inference.  We need to account for runtime memory overhead too.
    """
    moe_config: MoEConfig
    device: DeviceMemory
    precision: PrecisionConfig
    total_memory_gb: float          # Memory for ALL parameters
    active_memory_gb: float         # Memory for shared + top_k experts
    shared_memory_gb: float         # Memory for shared layers only
    single_expert_gb: float         # Memory for one expert
    fits_in_dram: bool              # Can the full model fit?
    needs_offloading: bool          # Do we need to offload experts?
    remaining_gb: float             # Free memory after loading model (negative = doesn't fit)
    expert_load_time_ms: float      # Time to load one expert from flash
    kv_cache_budget_gb: float       # Estimated memory left for KV cache


def analyze_memory(
    moe: MoEConfig,
    device: DeviceMemory,
    precision: PrecisionConfig,
    kv_cache_overhead_gb: float = 0.5,  # Rough estimate for KV cache + activations
) -> MemoryAnalysis:
    """Calculate memory requirements and feasibility.

    WHY include kv_cache_overhead_gb?  Because model weights are only part of
    the story.  During inference, the KV cache grows with sequence length and
    can easily consume 0.5-2 GB for long contexts.  A model that "fits" in
    memory but leaves no room for KV cache is useless.
    """
    # Convert billions of params to GB of memory
    total_memory_gb = moe.total_params_b * 1e9 * precision.bytes_per_param / (1024**3)
    active_memory_gb = moe.active_params_b * 1e9 * precision.bytes_per_param / (1024**3)
    shared_memory_gb = moe.shared_params_b * 1e9 * precision.bytes_per_param / (1024**3)
    single_expert_gb = moe.single_expert_params_b * 1e9 * precision.bytes_per_param / (1024**3)

    # Does the full model fit in available DRAM?
    remaining_gb = device.usable_gb - total_memory_gb - kv_cache_overhead_gb
    fits_in_dram = remaining_gb >= 0

    # Do we need expert offloading?
    # WHY this condition?  If we can't fit all experts but CAN fit shared +
    # top_k experts, offloading is viable.  If we can't even fit the shared
    # layers, this model simply cannot run on this device.
    min_runtime_memory = shared_memory_gb + (moe.top_k * single_expert_gb) + kv_cache_overhead_gb
    needs_offloading = not fits_in_dram and (min_runtime_memory <= device.usable_gb)

    # Time to load one expert from flash storage
    # WHY is this critical?  If expert loading takes 50ms and we need 2 experts
    # per token, that's 100ms of I/O per token -- completely destroying any
    # latency budget for real-time applications.
    expert_load_time_ms = (single_expert_gb / device.flash_bandwidth_gbps) * 1000

    # Memory budget remaining for KV cache
    if fits_in_dram:
        kv_budget = device.usable_gb - total_memory_gb
    elif needs_offloading:
        kv_budget = device.usable_gb - min_runtime_memory + kv_cache_overhead_gb
    else:
        kv_budget = 0.0

    return MemoryAnalysis(
        moe_config=moe,
        device=device,
        precision=precision,
        total_memory_gb=total_memory_gb,
        active_memory_gb=active_memory_gb,
        shared_memory_gb=shared_memory_gb,
        single_expert_gb=single_expert_gb,
        fits_in_dram=fits_in_dram,
        needs_offloading=needs_offloading,
        remaining_gb=remaining_gb,
        expert_load_time_ms=expert_load_time_ms,
        kv_cache_budget_gb=kv_budget,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_moe_overview(configs: List[MoEConfig]) -> None:
    """Print the fundamental MoE memory-vs-compute breakdown.

    This is the FIRST thing someone needs to understand about MoE on edge:
    total params != active params, and these two numbers have very different
    implications for memory vs compute.
    """
    print("\n" + "=" * 90)
    print("  MoE MODEL OVERVIEW: Total Parameters vs Active Parameters Per Token")
    print("=" * 90)
    print(f"\n  {'Model':<25} {'Total':>8} {'Shared':>8} {'Active':>8} "
          f"{'Experts':>8} {'Top-K':>6} {'Act%':>6}")
    print("  " + "-" * 72)

    for cfg in configs:
        print(f"  {cfg.name:<25} {cfg.total_params_b:>7.1f}B {cfg.shared_params_b:>7.1f}B "
              f"{cfg.active_params_b:>7.1f}B {cfg.expert_count:>8} {cfg.top_k:>6} "
              f"{cfg.activation_ratio * 100:>5.1f}%")

    print(f"\n  KEY INSIGHT: Mixtral 8x7B has 46.7B params but only activates ~{MOE_CONFIGS[0].active_params_b:.1f}B")
    print(f"  per token.  It computes like a ~{MOE_CONFIGS[0].active_params_b:.0f}B dense model but needs")
    print(f"  ~{MOE_CONFIGS[0].total_params_b:.0f}B worth of memory.  On edge, memory is the constraint,")
    print(f"  not compute -- so this is the WORST ratio for edge deployment.")


def print_precision_table(configs: List[MoEConfig], precisions: List[PrecisionConfig]) -> None:
    """Show memory requirements at different precisions.

    WHY show all precisions?  Because quantization is the FIRST line of defense
    for fitting MoE on edge.  If INT4 makes it fit, we can avoid the complexity
    of expert offloading entirely.
    """
    print("\n" + "=" * 90)
    print("  MEMORY REQUIREMENTS BY PRECISION (GB, total model weights)")
    print("=" * 90)

    header = f"  {'Model':<25}"
    for p in precisions:
        header += f" {p.name:>10}"
    print(header)
    print("  " + "-" * (25 + 11 * len(precisions)))

    for cfg in configs:
        row = f"  {cfg.name:<25}"
        for p in precisions:
            mem_gb = cfg.total_params_b * 1e9 * p.bytes_per_param / (1024**3)
            row += f" {mem_gb:>9.1f}G"
        print(row)

    print(f"\n  NOTE: These are WEIGHT-ONLY memory.  Add 0.5-2 GB for KV cache,")
    print(f"  activations, and framework overhead during actual inference.")


def print_device_feasibility(
    configs: List[MoEConfig],
    devices: List[DeviceMemory],
    precisions: List[PrecisionConfig],
) -> None:
    """The money table: can each model fit on each device at each precision?

    WHY a feasibility matrix?  Because the deployment decision is binary: either
    the model fits and you can serve it, or it doesn't and you can't.  This
    matrix gives you the answer at a glance.
    """
    print("\n" + "=" * 90)
    print("  DEVICE FEASIBILITY MATRIX")
    print("  Legend: [OK] = fits in DRAM  [OF] = needs offloading  [XX] = impossible")
    print("=" * 90)

    # Focus on the most practical precisions
    practical_precisions = [p for p in precisions if p.name in ("FP16/BF16", "INT8", "INT4")]

    for device in devices:
        print(f"\n  --- {device.name} ({device.usable_gb:.0f} GB usable) ---")
        header = f"  {'Model':<25}"
        for p in practical_precisions:
            header += f" {p.name:>10}"
        print(header)
        print("  " + "-" * (25 + 11 * len(practical_precisions)))

        for cfg in configs:
            row = f"  {cfg.name:<25}"
            for p in practical_precisions:
                analysis = analyze_memory(cfg, device, p)
                if analysis.fits_in_dram:
                    row += f"     {'[OK]':>5}"
                elif analysis.needs_offloading:
                    row += f"     {'[OF]':>5}"
                else:
                    row += f"     {'[XX]':>5}"
            print(row)


def print_offloading_analysis(
    configs: List[MoEConfig],
    devices: List[DeviceMemory],
    precision: PrecisionConfig,
) -> None:
    """Deep dive into expert offloading latency.

    WHY analyze offloading latency separately?  Because "it fits with offloading"
    is not the same as "it's fast enough with offloading."  If loading an expert
    from flash takes 200ms, the model is technically runnable but practically
    useless for interactive applications.
    """
    print("\n" + "=" * 90)
    print(f"  EXPERT OFFLOADING LATENCY ANALYSIS (at {precision.name})")
    print("=" * 90)
    print(f"\n  When the full MoE doesn't fit in DRAM, we keep shared layers in memory")
    print(f"  and load experts on-demand from flash/UFS storage.\n")

    for cfg in configs:
        print(f"  --- {cfg.name} ---")
        single_expert_gb = cfg.single_expert_params_b * 1e9 * precision.bytes_per_param / (1024**3)
        shared_gb = cfg.shared_params_b * 1e9 * precision.bytes_per_param / (1024**3)

        print(f"    Shared layers (always in DRAM):  {shared_gb:.2f} GB")
        print(f"    Single expert size:              {single_expert_gb:.3f} GB ({single_expert_gb * 1024:.0f} MB)")
        print(f"    Active experts per token:        {cfg.top_k}")
        print(f"    Total expert load per token:     {single_expert_gb * cfg.top_k:.3f} GB")

        for device in devices:
            load_time_ms = (single_expert_gb * cfg.top_k / device.flash_bandwidth_gbps) * 1000
            # WHY compare against 100ms?  Because 100ms is roughly the threshold
            # for "interactive" response.  If expert loading alone exceeds this,
            # the user experience becomes unacceptably sluggish.
            status = "OK" if load_time_ms < 50 else ("SLOW" if load_time_ms < 200 else "UNUSABLE")
            print(f"    {device.name:<45} {load_time_ms:>8.1f} ms [{status}]")

        print()


def print_compute_vs_memory_summary() -> None:
    """The conceptual summary: why MoE is paradoxical on edge.

    This is the insight that connects everything in this script.
    """
    print("\n" + "=" * 90)
    print("  THE MoE EDGE PARADOX")
    print("=" * 90)
    print("""
  MoE was designed for TRAINING EFFICIENCY:
    - More parameters = better model quality
    - Sparse activation = same compute cost as a smaller dense model
    - 8 experts, activate 2 = 4x more parameters at roughly the same FLOPs

  But edge inference is MEMORY-BANDWIDTH-LIMITED, not compute-limited:
    - All 8 experts must be stored (47B params of weight memory)
    - Only 2 experts are used per token (~13B params of compute)
    - The unused 6 experts waste 73% of the DRAM budget

  Patterson: "MoE allows model size to grow significantly... While helping
  training, MoE exacerbates inference by expanding memory."

  THE DECISION TREE:
  1. Does the full MoE fit in DRAM at your target precision?
     YES -> Deploy as-is, enjoy the quality boost.
     NO  -> Continue to step 2.

  2. Does shared_layers + top_k experts fit in DRAM?
     YES -> Expert offloading is viable (see script 02).
            But check the offloading latency!
     NO  -> This model cannot run on this device.
            Use a smaller MoE or a dense model instead.

  3. Is offloading latency acceptable (< 50ms per token)?
     YES -> Deploy with flash-tiered storage (see 05_edge_specific/).
     NO  -> Expert caching can help if inputs have locality.
            Otherwise, choose a smaller model.

  BOTTOM LINE: On edge devices with < 8 GB usable DRAM, only small
  purpose-built MoEs (< 3B total params at INT4) can run without offloading.
  For anything larger, expert offloading from flash is the key technique.
    """)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_memory_landscape(configs: List[MoEConfig], precisions: List[PrecisionConfig]) -> None:
    """Visualize total vs active memory across models and precisions.

    WHY a chart?  Because the memory landscape has multiple dimensions
    (model size, precision, active fraction) and a table alone doesn't
    convey the exponential spread between configurations.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("  [SKIP] matplotlib not available, skipping visualization.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # --- Left panel: Total memory by precision ---
    ax1 = axes[0]
    x = np.arange(len(configs))
    width = 0.15
    practical = [p for p in precisions if p.name in ("FP16/BF16", "INT8", "INT4", "INT3")]

    for i, prec in enumerate(practical):
        mem_values = [
            cfg.total_params_b * 1e9 * prec.bytes_per_param / (1024**3)
            for cfg in configs
        ]
        offset = (i - len(practical) / 2 + 0.5) * width
        bars = ax1.bar(x + offset, mem_values, width, label=prec.name, alpha=0.85)

    # Draw device memory limits as horizontal lines
    device_colors = ['red', 'orange', 'green', 'purple']
    for dev, color in zip(DEVICE_SPECS, device_colors):
        ax1.axhline(y=dev.usable_gb, color=color, linestyle='--', alpha=0.6,
                     label=f"{dev.name.split('(')[0].strip()} ({dev.usable_gb}GB)")

    ax1.set_xlabel("Model")
    ax1.set_ylabel("Total Weight Memory (GB)")
    ax1.set_title("Total MoE Weight Memory vs Device Limits")
    ax1.set_xticks(x)
    ax1.set_xticklabels([c.name for c in configs], rotation=30, ha='right', fontsize=8)
    ax1.legend(fontsize=7, loc='upper right')
    ax1.set_yscale('log')
    ax1.grid(axis='y', alpha=0.3)

    # --- Right panel: Active vs total memory (the MoE paradox) ---
    ax2 = axes[1]
    # Use INT4 as the practical edge precision
    int4 = next(p for p in precisions if p.name == "INT4")

    total_mems = [cfg.total_params_b * 1e9 * int4.bytes_per_param / (1024**3) for cfg in configs]
    active_mems = [cfg.active_params_b * 1e9 * int4.bytes_per_param / (1024**3) for cfg in configs]
    wasted_mems = [t - a for t, a in zip(total_mems, active_mems)]

    bars_active = ax2.bar(x, active_mems, 0.5, label='Active (used per token)', color='#2ecc71')
    bars_wasted = ax2.bar(x, wasted_mems, 0.5, bottom=active_mems,
                          label='Inactive (wasted DRAM)', color='#e74c3c', alpha=0.6)

    # Annotate activation ratios
    for i, cfg in enumerate(configs):
        ax2.annotate(f'{cfg.activation_ratio*100:.0f}% active',
                     xy=(i, total_mems[i]), xytext=(0, 5),
                     textcoords='offset points', ha='center', fontsize=8, fontweight='bold')

    for dev, color in zip(DEVICE_SPECS[:2], ['red', 'orange']):
        ax2.axhline(y=dev.usable_gb, color=color, linestyle='--', alpha=0.6,
                     label=f"{dev.name.split('(')[0].strip()} ({dev.usable_gb}GB)")

    ax2.set_xlabel("Model")
    ax2.set_ylabel("Weight Memory at INT4 (GB)")
    ax2.set_title("The MoE Paradox: Active vs Wasted Memory")
    ax2.set_xticks(x)
    ax2.set_xticklabels([c.name for c in configs], rotation=30, ha='right', fontsize=8)
    ax2.legend(fontsize=7)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig("/Users/mihir/edge-ai-inference/07_moe_on_edge/01_memory_landscape.png",
                dpi=150, bbox_inches='tight')
    print("\n  [SAVED] Memory landscape chart -> 07_moe_on_edge/01_memory_landscape.png")
    plt.close()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main analysis workflow.

    This script answers the fundamental question for MoE on edge:
    "Given my device's memory budget and my model's architecture,
     can I deploy this MoE, and if so, how?"
    """
    print("=" * 90)
    print("  SCRIPT 01: MoE Expert Memory Calculator")
    print("  Quantifying the memory-vs-compute tradeoff for Mixture-of-Experts on edge devices")
    print("=" * 90)

    # --- Step 1: Show the MoE parameter breakdown ---
    # WHY start here?  Because understanding total vs active params is the
    # prerequisite for everything else.  If you don't understand this split,
    # the rest of MoE deployment analysis is meaningless.
    print_moe_overview(MOE_CONFIGS)

    # --- Step 2: Show memory requirements at different precisions ---
    # WHY precisions?  Because quantization is the cheapest optimization
    # (no architecture changes, minimal quality impact at INT8, tolerable
    # at INT4).  If quantization alone makes the model fit, we're done.
    print_precision_table(MOE_CONFIGS, PRECISIONS)

    # --- Step 3: Device feasibility matrix ---
    # WHY a matrix?  Because the deployment decision depends on the
    # intersection of model, device, and precision.  A matrix shows this
    # three-way relationship at a glance.
    print_device_feasibility(MOE_CONFIGS, DEVICE_SPECS, PRECISIONS)

    # --- Step 4: Expert offloading latency analysis ---
    # WHY focus on INT4?  Because on edge devices, INT4 is the most
    # common deployment precision.  It's the best balance of quality and
    # memory efficiency for weight-only quantization.
    int4_precision = next(p for p in PRECISIONS if p.name == "INT4")
    print_offloading_analysis(MOE_CONFIGS, DEVICE_SPECS, int4_precision)

    # --- Step 5: The conceptual summary ---
    print_compute_vs_memory_summary()

    # --- Step 6: Visualization ---
    plot_memory_landscape(MOE_CONFIGS, PRECISIONS)

    # --- Final summary ---
    print("\n" + "=" * 90)
    print("  QUANTITATIVE SUMMARY")
    print("=" * 90)
    flagship = DEVICE_SPECS[0]  # Snapdragon 8 Gen 3
    print(f"\n  Target device: {flagship.name}")
    print(f"  Usable DRAM:   {flagship.usable_gb} GB")
    print(f"  Flash BW:      {flagship.flash_bandwidth_gbps} GB/s\n")

    for cfg in MOE_CONFIGS:
        analysis = analyze_memory(cfg, flagship, int4_precision)
        status = ("FITS" if analysis.fits_in_dram
                  else "OFFLOAD" if analysis.needs_offloading
                  else "NO-GO")
        print(f"  {cfg.name:<25}  INT4: {analysis.total_memory_gb:>6.1f} GB  "
              f"Active: {analysis.active_memory_gb:>5.1f} GB  "
              f"Expert load: {analysis.expert_load_time_ms:>6.1f} ms  "
              f"[{status}]")

    print(f"\n  CONCLUSION: On a flagship phone with {flagship.usable_gb} GB usable DRAM,")
    print(f"  only the smallest MoE models (< ~{flagship.usable_gb * 2:.0f}B params at INT4) fit")
    print(f"  without expert offloading.  Larger MoEs require flash-tiered storage")
    print(f"  (see 05_edge_specific/) and the latency cost of expert loading must be")
    print(f"  carefully evaluated against your application's SLA.")


if __name__ == "__main__":
    main()
