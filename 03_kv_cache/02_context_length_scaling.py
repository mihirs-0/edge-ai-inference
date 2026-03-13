"""
Context Length Scaling — The Memory Wall Visualized
====================================================

WHY THIS FILE EXISTS:
    Script 01 computed whether a configuration fits.  This script shows
    HOW the situation deteriorates as context grows.  We simulate the
    decode loop analytically, computing memory consumption, per-token
    latency, and throughput at each sequence position.  Then we plot the
    curves and mark the "wall" — the context length where device memory
    is exhausted and inference must stop.

KEY INSIGHT:
    "This is the hard ceiling for on-device agentic AI.  If your agent
    needs 32K context for a complex task, but the device tops out at 8K,
    you MUST offload to cloud."

    Agentic workflows accumulate context fast: system prompt + tool
    definitions + conversation history + retrieved documents + tool
    call/response pairs.  A single complex task can easily require
    10K-30K tokens of context.  This script shows exactly where that
    breaks on-device.

ANALYTICAL MODEL:
    - Memory at position t: weight_mem + kv_cache(t) + overhead
    - Latency per token at position t: weight_read_time + kv_read_time(t)
      (bandwidth-bound decode: each token reads all weights + full KV cache)
    - Throughput = 1 / latency_per_token

Usage:
    python 02_context_length_scaling.py

    Produces: context_length_scaling.png
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import math

# =============================================================================
# Attempt matplotlib import — graceful fallback to text-only output
# =============================================================================
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend — no display needed
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("  [NOTE] matplotlib not available — will produce text output only.")


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class ModelSpec:
    """Transformer specification for KV cache and latency analysis."""
    name: str
    num_layers: int
    num_kv_heads: int
    num_q_heads: int
    head_dim: int
    params_b: float         # billions of parameters
    color: str = "blue"     # for plotting


@dataclass
class DeviceSpec:
    """Device characteristics for latency modeling."""
    name: str
    available_mb: float     # available memory for AI workload (MB)
    bandwidth_gb_s: float   # LPDDR memory bandwidth (GB/s)


@dataclass
class ScalingCurves:
    """All computed curves for a model on a device."""
    model_name: str
    context_lengths: np.ndarray      # sequence positions
    memory_mb: np.ndarray            # total memory at each position
    kv_cache_mb: np.ndarray          # KV cache component only
    latency_ms: np.ndarray           # per-token latency
    throughput_tps: np.ndarray       # tokens per second
    wall_position: Optional[int]     # context length where memory is exhausted
    max_context: int                 # maximum feasible context length


# =============================================================================
# Model and Device Definitions
# =============================================================================

MODELS: List[ModelSpec] = [
    ModelSpec("Llama-3.2-1B", 16, 8, 16, 128, 1.2, "tab:blue"),
    ModelSpec("Llama-3.2-3B", 28, 8, 24, 128, 3.2, "tab:orange"),
    ModelSpec("Llama-3-8B",   32, 8, 32, 128, 8.0, "tab:red"),
    ModelSpec("Phi-3-mini",   32, 8, 32,  96, 3.8, "tab:green"),
    ModelSpec("Gemma-2B",     18, 1,  8, 256, 2.5, "tab:purple"),
]

# WHY the Snapdragon 8 Elite: This is Qualcomm's flagship (2024/2025).
# It represents the BEST CASE for on-device inference.  If a configuration
# doesn't work here, it won't work anywhere on mobile.
DEVICE = DeviceSpec(
    name="Snapdragon 8 Elite",
    available_mb=4096.0,   # ~4 GB available for AI after OS/apps
    bandwidth_gb_s=77.0,   # LPDDR5X peak bandwidth
)

# Precision: INT8 weights, FP16 KV cache — realistic edge configuration
WEIGHT_BYTES: float = 1.0   # INT8
CACHE_BYTES: float = 2.0    # FP16
RUNTIME_OVERHEAD_MB: float = 200.0


# =============================================================================
# Analytical Compute Functions
# =============================================================================

def compute_scaling_curves(
    model: ModelSpec,
    device: DeviceSpec,
    max_seq: int = 32768,
    step: int = 64,
) -> ScalingCurves:
    """
    Compute memory, latency, and throughput curves across context lengths.

    WHY analytical (not measured):
    - We want to show the FUNDAMENTAL scaling behavior, not noise.
    - The bandwidth-bound decode model is well-established: each decode
      step reads all model weights + the entire KV cache from DRAM.
    - Real measurements would require actual model weights and hardware.
      The analytical model gives the correct shape and reasonable numbers.

    Memory model:
        total(t) = weight_mem + kv_cache(t) + overhead
        kv_cache(t) = 2 * L * H_kv * d_h * t * bytes_per_elem / 1024^2

    Latency model (bandwidth-bound decode):
        latency(t) = (weight_bytes + kv_cache_bytes(t)) / bandwidth
        This assumes each decode step is memory-bandwidth-bound, which is
        true for batch_size=1 (the on-device case).

    Throughput:
        throughput(t) = 1 / latency(t)
    """
    # Fixed costs
    weight_bytes_total = model.params_b * 1e9 * WEIGHT_BYTES
    weight_mb = weight_bytes_total / (1024 ** 2)

    # Per-token KV cache cost
    # WHY this formula: each token adds one K vector and one V vector
    # per layer per KV head, each of size head_dim * cache_bytes
    per_token_kv_bytes = (
        2 * model.num_layers * model.num_kv_heads * model.head_dim * CACHE_BYTES
    )

    # Generate context length array
    context_lengths = np.arange(step, max_seq + 1, step)

    # KV cache at each context length
    kv_cache_bytes_arr = per_token_kv_bytes * context_lengths
    kv_cache_mb_arr = kv_cache_bytes_arr / (1024 ** 2)

    # Total memory
    memory_mb = weight_mb + kv_cache_mb_arr + RUNTIME_OVERHEAD_MB

    # Latency per token (bandwidth-bound)
    # WHY bandwidth-bound: For batch_size=1 decode, the operation is
    # reading weights and KV cache (memory-bound), not doing compute
    # (compute-bound).  This is the "memory wall" in action.
    total_read_bytes = weight_bytes_total + kv_cache_bytes_arr
    latency_s = total_read_bytes / (device.bandwidth_gb_s * 1e9)
    latency_ms = latency_s * 1000

    # Throughput (tokens per second)
    throughput_tps = 1.0 / latency_s

    # Find the memory wall — where total memory exceeds device budget
    wall_mask = memory_mb > device.available_mb
    if np.any(wall_mask):
        wall_idx = np.argmax(wall_mask)
        wall_position = int(context_lengths[wall_idx])
    else:
        wall_idx = None
        wall_position = None

    # Maximum feasible context length
    feasible_mask = memory_mb <= device.available_mb
    if np.any(feasible_mask):
        max_context = int(context_lengths[feasible_mask][-1])
    else:
        max_context = 0

    return ScalingCurves(
        model_name=model.name,
        context_lengths=context_lengths,
        memory_mb=memory_mb,
        kv_cache_mb=kv_cache_mb_arr,
        latency_ms=latency_ms,
        throughput_tps=throughput_tps,
        wall_position=wall_position,
        max_context=max_context,
    )


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_scaling_curves(
    all_curves: List[ScalingCurves],
    device: DeviceSpec,
    save_path: str = "context_length_scaling.png",
) -> None:
    """
    Create a three-panel plot showing memory, latency, and throughput scaling.

    Panel 1 — Memory vs. Context Length:
        Shows the linear KV cache growth with a horizontal line at the device
        memory budget.  Where the curve crosses the line = the wall.

    Panel 2 — Per-Token Latency vs. Context Length:
        Shows how each decode step gets slower as more KV cache must be read.
        This is the "long context makes everything slow" effect.

    Panel 3 — Throughput vs. Context Length:
        The inverse of latency.  Shows the graceful degradation from fast
        (short context) to painfully slow (long context).

    WHY three panels: Memory tells you IF it fits.  Latency tells you if
    the user experience is acceptable.  Throughput is the metric product
    teams actually care about — "how many tokens per second?"
    """
    if not HAS_MATPLOTLIB:
        print("  [SKIP] Cannot generate plot — matplotlib not installed.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    fig.suptitle(
        f"Context Length Scaling on {device.name} (W-INT8, KV-FP16)",
        fontsize=14, fontweight='bold', y=0.98
    )

    # --- Panel 1: Memory ---
    ax_mem = axes[0]
    ax_mem.set_title("Total Memory Consumption", fontsize=12, fontweight='bold')
    ax_mem.set_xlabel("Context Length (tokens)")
    ax_mem.set_ylabel("Memory (MB)")

    # Draw the device budget line FIRST so it's behind the curves
    ax_mem.axhline(
        y=device.available_mb, color='red', linestyle='--', linewidth=2,
        label=f'Device budget ({device.available_mb/1024:.0f} GB)', alpha=0.8
    )

    for curves in all_curves:
        model = next(m for m in MODELS if m.name == curves.model_name)
        ax_mem.plot(
            curves.context_lengths, curves.memory_mb,
            color=model.color, linewidth=2, label=curves.model_name
        )

        # Mark the wall with a vertical dotted line and annotation
        if curves.wall_position is not None:
            ax_mem.axvline(
                x=curves.wall_position, color=model.color,
                linestyle=':', linewidth=1, alpha=0.6
            )
            # Place annotation at the wall
            ax_mem.annotate(
                f'{curves.wall_position//1024}K',
                xy=(curves.wall_position, device.available_mb),
                xytext=(curves.wall_position + 800, device.available_mb + 300),
                fontsize=8, color=model.color,
                arrowprops=dict(arrowstyle='->', color=model.color, lw=0.8),
            )

    ax_mem.legend(fontsize=8, loc='upper left')
    ax_mem.set_xlim(0, 33000)
    ax_mem.grid(True, alpha=0.3)

    # --- Panel 2: Latency ---
    ax_lat = axes[1]
    ax_lat.set_title("Per-Token Decode Latency", fontsize=12, fontweight='bold')
    ax_lat.set_xlabel("Context Length (tokens)")
    ax_lat.set_ylabel("Latency per Token (ms)")

    for curves in all_curves:
        model = next(m for m in MODELS if m.name == curves.model_name)
        # Only plot up to max feasible context (or all if it fits)
        if curves.max_context > 0:
            mask = curves.context_lengths <= curves.max_context
            ax_lat.plot(
                curves.context_lengths[mask], curves.latency_ms[mask],
                color=model.color, linewidth=2, label=curves.model_name
            )
            # Show the infeasible region as dashed
            if curves.wall_position is not None:
                infeasible = curves.context_lengths > curves.max_context
                ax_lat.plot(
                    curves.context_lengths[infeasible],
                    curves.latency_ms[infeasible],
                    color=model.color, linewidth=1, linestyle='--', alpha=0.3
                )

    ax_lat.legend(fontsize=8, loc='upper left')
    ax_lat.set_xlim(0, 33000)
    ax_lat.grid(True, alpha=0.3)

    # --- Panel 3: Throughput ---
    ax_tps = axes[2]
    ax_tps.set_title("Decode Throughput", fontsize=12, fontweight='bold')
    ax_tps.set_xlabel("Context Length (tokens)")
    ax_tps.set_ylabel("Tokens per Second")

    # WHY show throughput: Product teams think in tokens/sec, not latency.
    # "30 tokens/sec is great, 5 tokens/sec is painful, <1 is unusable."
    # The user-perceived threshold
    ax_tps.axhline(y=10, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    ax_tps.text(500, 11, 'Acceptable UX threshold (~10 tok/s)', fontsize=7, color='gray')

    for curves in all_curves:
        model = next(m for m in MODELS if m.name == curves.model_name)
        if curves.max_context > 0:
            mask = curves.context_lengths <= curves.max_context
            ax_tps.plot(
                curves.context_lengths[mask], curves.throughput_tps[mask],
                color=model.color, linewidth=2, label=curves.model_name
            )
            if curves.wall_position is not None:
                infeasible = curves.context_lengths > curves.max_context
                ax_tps.plot(
                    curves.context_lengths[infeasible],
                    curves.throughput_tps[infeasible],
                    color=model.color, linewidth=1, linestyle='--', alpha=0.3
                )

    ax_tps.legend(fontsize=8, loc='upper right')
    ax_tps.set_xlim(0, 33000)
    ax_tps.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  [SAVED] {save_path}")
    plt.close()


def plot_memory_breakdown(
    all_curves: List[ScalingCurves],
    device: DeviceSpec,
    save_path: str = "memory_breakdown.png",
) -> None:
    """
    Stacked area chart showing weight vs KV cache vs overhead memory.

    WHY this plot: It makes viscerally clear that at long context, the
    KV cache is nearly ALL of the memory usage.  Weights become a footnote.
    """
    if not HAS_MATPLOTLIB:
        return

    fig, axes = plt.subplots(1, len(all_curves), figsize=(5 * len(all_curves), 5))
    if len(all_curves) == 1:
        axes = [axes]

    fig.suptitle(
        "Memory Breakdown: Weights vs KV Cache vs Overhead",
        fontsize=13, fontweight='bold'
    )

    for ax, curves in zip(axes, all_curves):
        model = next(m for m in MODELS if m.name == curves.model_name)
        weight_mb = model.params_b * 1e9 * WEIGHT_BYTES / (1024**2)

        ctx = curves.context_lengths
        weights_arr = np.full_like(ctx, weight_mb, dtype=float)
        overhead_arr = np.full_like(ctx, RUNTIME_OVERHEAD_MB, dtype=float)

        ax.stackplot(
            ctx,
            overhead_arr, weights_arr, curves.kv_cache_mb,
            labels=['Runtime Overhead', 'Weights', 'KV Cache'],
            colors=['#d4d4d4', '#6baed6', '#e6550d'],
            alpha=0.85,
        )
        ax.axhline(
            y=device.available_mb, color='red', linestyle='--',
            linewidth=2, label='Device Budget'
        )
        if curves.wall_position:
            ax.axvline(
                x=curves.wall_position, color='red', linestyle=':',
                linewidth=1, alpha=0.5
            )
            ax.text(
                curves.wall_position, device.available_mb * 0.2,
                f'  WALL\n  {curves.wall_position//1024}K',
                fontsize=8, color='red', fontweight='bold'
            )

        ax.set_title(curves.model_name, fontsize=11, fontweight='bold')
        ax.set_xlabel("Context Length")
        ax.set_ylabel("Memory (MB)")
        ax.legend(fontsize=7, loc='upper left')
        ax.set_xlim(0, 33000)
        ax.grid(True, alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  [SAVED] {save_path}")
    plt.close()


# =============================================================================
# Text-based Output (always runs, even without matplotlib)
# =============================================================================

def print_scaling_summary(
    all_curves: List[ScalingCurves],
    device: DeviceSpec,
) -> None:
    """Print a narrative summary of the scaling analysis."""

    print()
    print("=" * 100)
    print("  CONTEXT LENGTH SCALING ANALYSIS")
    print(f"  Device: {device.name} | Available: {device.available_mb / 1024:.1f} GB | "
          f"Bandwidth: {device.bandwidth_gb_s} GB/s")
    print("  Precision: W-INT8, KV-FP16 (realistic edge configuration)")
    print("=" * 100)
    print()

    # --- Summary table ---
    print(f"  {'Model':<18} {'Max Ctx':>10} {'Wall At':>10} "
          f"{'Latency@1K':>12} {'Latency@4K':>12} {'TPS@1K':>10} {'TPS@4K':>10}")
    print(f"  {'-'*18} {'-'*10} {'-'*10} {'-'*12} {'-'*12} {'-'*10} {'-'*10}")

    for curves in all_curves:
        wall_str = f"{curves.wall_position:,}" if curves.wall_position else ">32K"
        max_ctx_str = f"{curves.max_context:,}" if curves.max_context > 0 else "NO FIT"

        # Find latency/throughput at specific context lengths
        idx_1k = np.searchsorted(curves.context_lengths, 1024)
        idx_4k = np.searchsorted(curves.context_lengths, 4096)

        if idx_1k < len(curves.latency_ms):
            lat_1k = f"{curves.latency_ms[idx_1k]:.1f} ms"
            tps_1k = f"{curves.throughput_tps[idx_1k]:.1f}"
        else:
            lat_1k = "N/A"
            tps_1k = "N/A"

        if idx_4k < len(curves.latency_ms) and curves.max_context >= 4096:
            lat_4k = f"{curves.latency_ms[idx_4k]:.1f} ms"
            tps_4k = f"{curves.throughput_tps[idx_4k]:.1f}"
        else:
            lat_4k = "OVERFLOW"
            tps_4k = "---"

        print(f"  {curves.model_name:<18} {max_ctx_str:>10} {wall_str:>10} "
              f"{lat_1k:>12} {lat_4k:>12} {tps_1k:>10} {tps_4k:>10}")

    print()

    # --- Narrative analysis ---
    print("  ANALYSIS:")
    print("  " + "-" * 60)
    print()

    for curves in all_curves:
        model = next(m for m in MODELS if m.name == curves.model_name)
        weight_mb = model.params_b * 1e9 * WEIGHT_BYTES / (1024**2)

        if curves.max_context == 0:
            print(f"  {curves.model_name}: CANNOT RUN on this device.")
            print(f"    Weights alone ({weight_mb:.0f} MB) + overhead exceed "
                  f"{device.available_mb:.0f} MB budget.")
            print()
            continue

        print(f"  {curves.model_name}:")
        print(f"    - Weight memory: {weight_mb:.0f} MB (fixed cost)")
        print(f"    - Max context before overflow: {curves.max_context:,} tokens")

        if curves.wall_position and curves.wall_position <= 8192:
            print(f"    - WARNING: Wall at {curves.wall_position:,} tokens — "
                  f"insufficient for RAG or agentic workloads (need 8K-32K)")
        elif curves.wall_position and curves.wall_position <= 16384:
            print(f"    - Moderate: Wall at {curves.wall_position:,} tokens — "
                  f"basic RAG possible, complex agentic workflows will fail")
        elif curves.wall_position is None:
            print(f"    - Excellent: No wall within 32K — this model fits comfortably")

        # Throughput assessment at max context
        if curves.max_context > 0:
            idx_max = np.searchsorted(curves.context_lengths, curves.max_context)
            idx_max = min(idx_max, len(curves.throughput_tps) - 1)
            tps_at_max = curves.throughput_tps[idx_max]
            if tps_at_max < 5:
                print(f"    - At max context: {tps_at_max:.1f} tok/s — PAINFULLY SLOW")
            elif tps_at_max < 15:
                print(f"    - At max context: {tps_at_max:.1f} tok/s — acceptable but sluggish")
            else:
                print(f"    - At max context: {tps_at_max:.1f} tok/s — good user experience")

        print()

    # --- The agentic AI message ---
    print()
    print("  " + "=" * 80)
    print("  THE AGENTIC AI CONSTRAINT")
    print("  " + "=" * 80)
    print()
    print("  This is the hard ceiling for on-device agentic AI.  If your agent needs")
    print("  32K context for a complex task, but the device tops out at 8K, you MUST")
    print("  offload to cloud.")
    print()
    print("  Agentic context budget breakdown (typical):")
    print("    - System prompt + persona:       500-1,000 tokens")
    print("    - Tool definitions (5-10 tools):   500-2,000 tokens")
    print("    - Conversation history:          1,000-5,000 tokens")
    print("    - Retrieved RAG documents:       2,000-8,000 tokens")
    print("    - Tool call/response pairs:      1,000-10,000 tokens")
    print("    -----------------------------------------------")
    print("    - TOTAL for complex task:        5,000-26,000 tokens")
    print()
    print("  Very few on-device configurations can handle the upper range.")
    print("  This is why hybrid cloud-edge architectures are the practical reality.")
    print()


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print()
    print("=" * 100)
    print("  CONTEXT LENGTH SCALING — THE MEMORY WALL VISUALIZED")
    print("  Simulating inference with increasing context to find the breaking point")
    print("=" * 100)

    # Compute scaling curves for all models
    all_curves: List[ScalingCurves] = []
    for model in MODELS:
        print(f"  Computing scaling curves for {model.name}...")
        curves = compute_scaling_curves(model, DEVICE, max_seq=32768, step=64)
        all_curves.append(curves)

    # Print text-based analysis (always works)
    print_scaling_summary(all_curves, DEVICE)

    # Generate plots (if matplotlib available)
    if HAS_MATPLOTLIB:
        print("  Generating plots...")
        import os
        # Save plots next to this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        plot_scaling_curves(
            all_curves, DEVICE,
            save_path=os.path.join(script_dir, "context_length_scaling.png")
        )
        plot_memory_breakdown(
            all_curves, DEVICE,
            save_path=os.path.join(script_dir, "memory_breakdown.png")
        )
        print()
        print("  Plots saved.  Open them to see the scaling curves and memory walls.")
    else:
        print("  [NOTE] Install matplotlib to generate visual plots:")
        print("         pip install matplotlib")

    print()
    print("  Next: 03_kv_cache_compression.py implements techniques to push the wall back.")
    print()
