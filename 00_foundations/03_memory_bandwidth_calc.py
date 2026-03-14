"""
03_memory_bandwidth_calc.py — First-Principles Memory Bandwidth Calculator
============================================================================

WHY THIS FILE EXISTS:
    During LLM decode, we generate ONE token at a time.  Each token requires
    reading (nearly) ALL model parameters from DRAM exactly once.  This gives
    us a brutally simple formula for the theoretical maximum decode throughput:

        tokens/sec <= memory_bandwidth / (num_parameters * bytes_per_parameter)

    This is a HARD CEILING.  No amount of clever scheduling, kernel fusion,
    or NPU TOPS can beat it.  The only ways to improve are:

        1. Increase bandwidth    (HBM vs LPDDR, higher-spec memory)
        2. Reduce num_parameters (smaller model, pruning, distillation)
        3. Reduce bytes_per_param (quantization: FP16 → INT8 → INT4)

    This script calculates this ceiling for a matrix of:
        - Model sizes:     1B, 3B, 7B, 13B parameters
        - Precisions:      FP16 (2 bytes), INT8 (1 byte), INT4 (0.5 bytes)
        - Memory systems:  LPDDR5 (50 GB/s, Snapdragon), HBM3e (4.8 TB/s, H100)

    The results reveal why quantization is EXISTENTIAL for edge deployment:
        - 7B FP16 on LPDDR5: ~3.6 tok/s theoretical max — barely usable
        - 7B INT4 on LPDDR5: ~14.3 tok/s theoretical max — conversational
        - The 4x speedup from FP16→INT4 comes ENTIRELY from reading fewer bytes

    This is the most important calculation in edge AI inference.

ASSUMPTIONS AND SIMPLIFICATIONS:
    - We ignore KV cache reads (they add ~5-15% overhead depending on context).
    - We ignore activation memory (tiny for batch=1 decode).
    - We ignore compute time (it's overlapped / negligible in memory-bound regime).
    - We assume 100% bandwidth utilization (real systems achieve 60-80%).
    - Real throughput will be LOWER than these numbers, not higher.

Run:
    python 03_memory_bandwidth_calc.py
"""

from dataclasses import dataclass
from typing import List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. DATA DEFINITIONS
# ---------------------------------------------------------------------------

@dataclass
class ModelSize:
    """
    WHY we track these specific sizes:
    - 1B:  Smallest practical LLM.  Fits on edge easily but limited capability.
    - 3B:  Sweet spot for on-device deployment (Llama 3.2 3B, Phi-3 mini).
    - 7B:  The workhorse size.  Good quality but challenging on edge.
    - 13B: Pushing the limits of what's feasible on mobile.  Needs aggressive
           quantization + possibly offloading.
    """
    name: str
    num_params: int  # total parameter count


@dataclass
class Precision:
    """
    WHY bytes_per_param is the critical number:
    During decode, DRAM traffic ≈ num_params * bytes_per_param.
    Halving bytes_per_param (e.g., FP16→INT8) approximately DOUBLES throughput,
    because we're deep in the memory-bound regime where performance scales
    linearly with arithmetic intensity.
    """
    name: str
    bytes_per_param: float
    color: str  # for plotting


@dataclass
class MemorySystem:
    """
    WHY bandwidth is destiny:
    This single number — bytes/sec from main memory — sets the hard ceiling
    for decode token rate.  Everything else is secondary.
    """
    name: str
    bandwidth_bytes_per_sec: float
    description: str


# --- Concrete instances ---

MODEL_SIZES = [
    ModelSize("1B",   1e9),
    ModelSize("3B",   3e9),
    ModelSize("7B",   7e9),
    ModelSize("13B", 13e9),
]

PRECISIONS = [
    Precision("FP16",  2.0,   "#e74c3c"),   # Red — worst case
    Precision("INT8",  1.0,   "#f39c12"),   # Orange — standard quantized
    Precision("INT4",  0.5,   "#27ae60"),   # Green — aggressive quantization
]

MEMORY_SYSTEMS = [
    MemorySystem(
        "LPDDR5 (Snapdragon 8 Elite)",
        51.2e9,
        "51.2 GB/s — typical flagship mobile SoC (shared across CPU/GPU/NPU)",
    ),
    MemorySystem(
        "Apple M4 Pro Unified Memory",
        273e9,
        "273 GB/s — Apple Silicon unified memory (CPU+GPU+Neural Engine share)",
    ),
    MemorySystem(
        "HBM3e (NVIDIA H100)",
        4.8e12,
        "4.8 TB/s — datacenter GPU with dedicated high-bandwidth memory",
    ),
]


# ---------------------------------------------------------------------------
# 2. THE CORE CALCULATION
# ---------------------------------------------------------------------------

def theoretical_max_tokens_per_sec(
    num_params: float,
    bytes_per_param: float,
    bandwidth: float,
) -> float:
    """
    The fundamental equation of LLM decode throughput.

    tokens/sec = bandwidth / (num_params * bytes_per_param)

    WHY this is a hard ceiling:
        Each decode step must read all weights once to produce one token.
        Reading N_params * B_per_param bytes at BW bytes/sec takes:
            time_per_token = (N_params * B_per_param) / BW
        Inverting:
            tokens_per_sec = BW / (N_params * B_per_param)

    WHY "approximately all weights":
        In a transformer, the linear layers (QKV projection, output projection,
        FFN up/down) account for ~99% of parameters.  Each is applied once per
        token during decode.  The remaining 1% (embeddings, norms) is negligible.
    """
    bytes_per_token = num_params * bytes_per_param
    return bandwidth / bytes_per_token


def model_memory_footprint_gb(num_params: float, bytes_per_param: float) -> float:
    """Total model size in GB.  Must fit in DRAM to run at all."""
    return (num_params * bytes_per_param) / (1024 ** 3)


# ---------------------------------------------------------------------------
# 3. ANALYSIS AND REPORTING
# ---------------------------------------------------------------------------

def print_throughput_tables() -> None:
    """Print human-readable tables of max decode throughput."""

    print()
    print("=" * 78)
    print("   THEORETICAL MAXIMUM DECODE THROUGHPUT (tokens/sec)")
    print("=" * 78)
    print()
    print("Formula:  tokens/sec = memory_bandwidth / (params * bytes_per_param)")
    print()
    print("This is a HARD CEILING.  Real throughput will be 60-80% of these numbers")
    print("due to imperfect bandwidth utilization, KV cache reads, and overhead.")
    print()

    for mem in MEMORY_SYSTEMS:
        bw = mem.bandwidth_bytes_per_sec
        bw_display = f"{bw / 1e9:.0f} GB/s" if bw < 1e12 else f"{bw / 1e12:.1f} TB/s"

        print(f"{'─' * 78}")
        print(f"  Memory: {mem.name} ({bw_display})")
        print(f"  {mem.description}")
        print(f"{'─' * 78}")
        print()

        # Table header
        header = f"  {'Model':<8}"
        for prec in PRECISIONS:
            header += f"  {prec.name:>10}"
        header += f"  {'Model Size (INT4)':>18}"
        print(header)
        print(f"  {'─' * 8}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 18}")

        for model in MODEL_SIZES:
            row = f"  {model.name:<8}"
            for prec in PRECISIONS:
                tps = theoretical_max_tokens_per_sec(model.num_params, prec.bytes_per_param, bw)
                # Format: show tok/s with appropriate precision
                if tps >= 100:
                    row += f"  {tps:>8.0f}/s"
                elif tps >= 10:
                    row += f"  {tps:>8.1f}/s"
                else:
                    row += f"  {tps:>8.1f}/s"

            # Also show model memory footprint at INT4 for context
            footprint = model_memory_footprint_gb(model.num_params, 0.5)
            row += f"  {footprint:>14.1f} GB"
            print(row)

        print()

    # --- Call out the critical numbers ---
    print("=" * 78)
    print("   CRITICAL NUMBERS FOR EDGE DEPLOYMENT")
    print("=" * 78)
    print()

    edge_bw = MEMORY_SYSTEMS[0].bandwidth_bytes_per_sec  # LPDDR5

    critical_cases = [
        ("7B FP16", 7e9, 2.0),
        ("7B INT8", 7e9, 1.0),
        ("7B INT4", 7e9, 0.5),
        ("3B INT4", 3e9, 0.5),
        ("1B INT4", 1e9, 0.5),
    ]

    print(f"  On Snapdragon 8 Elite ({edge_bw / 1e9:.0f} GB/s LPDDR5):")
    print()

    for name, params, bpp in critical_cases:
        tps = theoretical_max_tokens_per_sec(params, bpp, edge_bw)
        footprint = model_memory_footprint_gb(params, bpp)
        # WHY these thresholds: <5 tok/s is unusable for conversation,
        # 10-20 is acceptable, 30+ feels fast.
        if tps < 5:
            verdict = "TOO SLOW for real-time conversation"
        elif tps < 15:
            verdict = "Marginal — noticeable latency"
        elif tps < 30:
            verdict = "Acceptable for conversation"
        else:
            verdict = "Fast — good user experience"

        print(f"  {name:<12} → {tps:6.1f} tok/s  ({footprint:.1f} GB)  [{verdict}]")

    print()
    print("  KEY TAKEAWAY:")
    print("    7B FP16 on LPDDR5 gives ~3.6 tok/s — that's 1 word every ~0.5 seconds.")
    print("    7B INT4 on LPDDR5 gives ~14.3 tok/s — 4x faster, purely from quantization.")
    print()
    print("    This is why quantization is EXISTENTIAL for edge LLM deployment.")
    print("    It's not an optimization — it's a requirement.")
    print()
    print("    Qualcomm's NPU INT4 support isn't a nice-to-have; it's the difference")
    print("    between a model that can run conversationally and one that can't.")
    print()


def print_bandwidth_gap_analysis() -> None:
    """Show the growing gap between compute and bandwidth."""

    print("=" * 78)
    print("   THE MEMORY WALL: Why Bandwidth Can't Keep Up")
    print("=" * 78)
    print()
    print("  Historical growth rates (approximate, 2012-2024):")
    print()
    print("    GPU FLOPS:           ~80x growth  (Kepler → Hopper)")
    print("    GPU Memory Bandwidth: ~17x growth  (GDDR5 → HBM3e)")
    print("    Gap:                   ~4.7x — compute grew 4.7x faster than bandwidth")
    print()
    print("  On mobile (2015-2024):")
    print()
    print("    NPU TOPS:            ~100x growth  (first DSPs → Snapdragon 8 Elite)")
    print("    LPDDR Bandwidth:      ~5x growth   (LPDDR3 → LPDDR5X)")
    print("    Gap:                   ~20x — even worse on mobile!")
    print()
    print("  This divergence is the MEMORY WALL.  It means that as models get")
    print("  bigger and hardware gets more powerful, the memory-bound regime")
    print("  grows proportionally.  More TOPS doesn't help if you can't feed them.")
    print()
    print("  Implication for Qualcomm:")
    print("    Every generation of Snapdragon adds more NPU TOPS, but the LPDDR")
    print("    bandwidth grows slowly.  The only way to keep decode throughput")
    print("    scaling is to reduce bytes-per-parameter through quantization")
    print("    and to reduce total parameters through model architecture innovations.")
    print()


def generate_comparison_chart() -> None:
    """
    Generate a bar chart comparing decode throughput across configurations.
    Saves to PNG.
    """
    n_systems = len(MEMORY_SYSTEMS)
    fig, axes = plt.subplots(1, n_systems, figsize=(8 * n_systems, 7))

    for idx, mem in enumerate(MEMORY_SYSTEMS):
        ax = axes[idx]
        bw = mem.bandwidth_bytes_per_sec
        bw_display = f"{bw / 1e9:.0f} GB/s" if bw < 1e12 else f"{bw / 1e12:.1f} TB/s"

        model_names = [m.name for m in MODEL_SIZES]
        x = np.arange(len(model_names))
        width = 0.25

        for i, prec in enumerate(PRECISIONS):
            tps_values = [
                theoretical_max_tokens_per_sec(m.num_params, prec.bytes_per_param, bw)
                for m in MODEL_SIZES
            ]
            bars = ax.bar(
                x + i * width - width, tps_values,
                width=width, label=prec.name, color=prec.color, alpha=0.85,
                edgecolor="white", linewidth=0.5,
            )
            # Add value labels on bars
            for bar, val in zip(bars, tps_values):
                if val < 1000:
                    label = f"{val:.1f}" if val < 100 else f"{val:.0f}"
                else:
                    label = f"{val:.0f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    label, ha="center", va="bottom", fontsize=7, fontweight="bold",
                )

        # Add a "usability threshold" line at ~10 tok/s
        ax.axhline(y=10, color="red", linestyle="--", linewidth=1, alpha=0.7)
        ax.text(
            len(model_names) - 0.5, 11,
            "~10 tok/s: minimum for conversation",
            fontsize=8, color="red", ha="right",
        )

        ax.set_xlabel("Model Size", fontsize=12)
        ax.set_ylabel("Theoretical Max Tokens/sec (Decode)", fontsize=11)
        ax.set_title(f"{mem.name}\n({bw_display})", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)

        # Use log scale for HBM to keep it readable (values are huge)
        if bw > 1e12:
            ax.set_yscale("log")
            ax.set_ylabel("Theoretical Max Tokens/sec (log scale)", fontsize=11)
        else:
            # For LPDDR, cap y-axis to keep bars visible
            ax.set_ylim(0, max(
                theoretical_max_tokens_per_sec(m.num_params, 0.5, bw)
                for m in MODEL_SIZES
            ) * 1.25)

    fig.suptitle(
        "Decode Throughput: The Bandwidth Ceiling\n"
        "tokens/sec = bandwidth / (params * bytes_per_param)",
        fontsize=14, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    output_path = "00_foundations/bandwidth_ceiling_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  [Saved chart to: {output_path}]")
    plt.close()


def generate_quantization_impact_chart() -> None:
    """
    Show the speedup from quantization as a clean multiplier chart.
    This makes the case for why INT4 is existential on edge.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    edge_bw = MEMORY_SYSTEMS[0].bandwidth_bytes_per_sec

    # For each model size, show the speedup from FP16 → INT8 → INT4
    model_names = [m.name for m in MODEL_SIZES]
    x = np.arange(len(model_names))

    fp16_tps = [theoretical_max_tokens_per_sec(m.num_params, 2.0, edge_bw) for m in MODEL_SIZES]
    int8_tps = [theoretical_max_tokens_per_sec(m.num_params, 1.0, edge_bw) for m in MODEL_SIZES]
    int4_tps = [theoretical_max_tokens_per_sec(m.num_params, 0.5, edge_bw) for m in MODEL_SIZES]

    width = 0.25
    bars_fp16 = ax.bar(x - width, fp16_tps, width, label="FP16", color="#e74c3c", alpha=0.85)
    bars_int8 = ax.bar(x, int8_tps, width, label="INT8 (2x)", color="#f39c12", alpha=0.85)
    bars_int4 = ax.bar(x + width, int4_tps, width, label="INT4 (4x)", color="#27ae60", alpha=0.85)

    # Add value labels
    for bars in [bars_fp16, bars_int8, bars_int4]:
        for bar in bars:
            height = bar.get_height()
            label = f"{height:.1f}" if height < 100 else f"{height:.0f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2, height + 0.3,
                label, ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

    # Usability line
    ax.axhline(y=10, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
    ax.text(0.98, 10.5, "Minimum for real-time conversation (~10 tok/s)",
            transform=ax.get_yaxis_transform(), fontsize=9, color="red", ha="right")

    # Unusable line
    ax.axhline(y=5, color="darkred", linestyle=":", linewidth=1, alpha=0.5)
    ax.text(0.98, 5.5, "Unusable (<5 tok/s)",
            transform=ax.get_yaxis_transform(), fontsize=8, color="darkred", ha="right")

    ax.set_xlabel("Model Size", fontsize=13)
    ax.set_ylabel("Theoretical Max Tokens/sec (Decode)", fontsize=13)
    ax.set_title(
        "Quantization Impact on Edge Decode Throughput\n"
        f"Snapdragon 8 Elite — LPDDR5 @ {edge_bw / 1e9:.0f} GB/s",
        fontsize=13, fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=12)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Annotate the 7B story
    ax.annotate(
        "7B FP16: 3.6 tok/s (unusable)\n7B INT4: 14.3 tok/s (usable!)\n→ 4x from quantization alone",
        xy=(2 - width, fp16_tps[2]),
        xytext=(0.5, fp16_tps[2] + 18),
        fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
        arrowprops=dict(arrowstyle="->", color="gray", lw=1.2),
    )

    plt.tight_layout()
    output_path = "00_foundations/quantization_impact_edge.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  [Saved chart to: {output_path}]")
    plt.close()


# ---------------------------------------------------------------------------
# 4. MAIN
# ---------------------------------------------------------------------------

def main():
    print("=" * 78)
    print("   MEMORY BANDWIDTH CALCULATOR: The Hard Ceiling on Decode Speed")
    print("=" * 78)
    print()
    print("During LLM decode, each token requires reading ~ALL model parameters")
    print("from DRAM.  This gives us a simple but inescapable formula:")
    print()
    print("    tokens/sec = memory_bandwidth / (num_params * bytes_per_param)")
    print()
    print("Let's calculate this ceiling for realistic configurations.")
    print()

    # Core analysis
    print_throughput_tables()
    print_bandwidth_gap_analysis()

    # Generate visualizations
    print("Generating comparison charts...")
    generate_comparison_chart()
    generate_quantization_impact_chart()

    # TinyLlama-specific calculations
    print()
    print("=" * 78)
    print("   TINYLLAMA 1.1B — Our Reference Model")
    print("=" * 78)
    print()
    print("  TinyLlama-1.1B: 1,100,048,384 parameters")
    print("  Architecture: 22 layers, 32 Q-heads, 4 KV-heads (GQA), head_dim=64")
    print()

    tinyllama_params = 1_100_048_384
    for prec in PRECISIONS:
        size_gb = model_memory_footprint_gb(tinyllama_params, prec.bytes_per_param)
        print(f"  At {prec.name}: {size_gb:.2f} GB")
        for mem in MEMORY_SYSTEMS:
            bw = mem.bandwidth_bytes_per_sec
            tps = theoretical_max_tokens_per_sec(tinyllama_params, prec.bytes_per_param, bw)
            print(f"    → {mem.name}: {tps:.1f} tok/s theoretical max")
        print()

    # Final summary
    print()
    print("=" * 78)
    print("   SUMMARY: What This Means for Edge AI Strategy")
    print("=" * 78)
    print()
    print("  1. QUANTIZATION IS NON-NEGOTIABLE")
    print("     FP16 → INT4 gives a 4x throughput boost on any bandwidth-limited")
    print("     platform.  On Snapdragon's 50 GB/s, this is the difference between")
    print("     3.6 tok/s (unusable) and 14.3 tok/s (conversational) for a 7B model.")
    print()
    print("  2. MODEL SIZE SELECTION IS A BANDWIDTH DECISION")
    print("     Choosing 3B over 7B isn't just about compute — it's about fitting")
    print("     within the bandwidth budget.  3B INT4 gives ~33 tok/s on LPDDR5,")
    print("     which is genuinely fast.")
    print()
    print("  3. THE DATACENTER-EDGE GAP IS ~96x IN BANDWIDTH")
    print("     H100 HBM3e (4.8 TB/s) vs Snapdragon LPDDR5 (50 GB/s) = 96x gap.")
    print("     This 96x bandwidth gap maps directly to a 96x decode throughput gap")
    print("     for the same model at the same precision.  There's no magic.")
    print()
    print("  4. EVERY QUALCOMM OPTIMIZATION IS ABOUT BYTES")
    print("     - Quantization:        Fewer bytes per parameter")
    print("     - KV cache compression: Fewer bytes per cached token")
    print("     - Operator fusion:      Fewer round-trips to DRAM")
    print("     - Weight sharing/MoE:   Fewer active parameters per token")
    print("     - Speculative decode:   More useful tokens per byte read")
    print()
    print("     The unifying theme: DO MORE WITH EACH BYTE FROM LPDDR.")
    print()


if __name__ == "__main__":
    main()
