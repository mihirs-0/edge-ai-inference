"""
02_roofline_analysis.py — Roofline Model for Edge vs. Datacenter Inference
===========================================================================

WHY THIS FILE EXISTS:
    The roofline model is the single most useful analytical tool for
    understanding WHY a workload is slow.  It plots achievable performance
    (FLOPS/sec) as a function of arithmetic intensity (FLOPS/byte).

    The roofline has two regimes:
        1. MEMORY-BOUND (left of the ridge):  Performance is limited by
           how fast we can feed data to the compute units.
           Achievable FLOPS/sec = bandwidth * arithmetic_intensity
        2. COMPUTE-BOUND (right of the ridge):  Performance is limited by
           the raw compute capacity.
           Achievable FLOPS/sec = peak_FLOPS

    The "ridge point" is where these two lines meet:
        ridge_point = peak_FLOPS / peak_bandwidth  (in FLOPS/byte)

    WHY THIS MATTERS FOR EDGE AI:
        LLM decode has an arithmetic intensity of ~1-2 FLOPS/byte (FP16) or
        ~2-4 FLOPS/byte (INT8).  The ridge point for Snapdragon 8 Elite is
        ~1,500 ops/byte.  That means decode is ~1000x below the ridge.

        Even on an H100 (ridge ~1,181), decode is deep in memory-bound territory.
        But the key insight is: on edge, the bandwidth is ~68x LOWER than
        datacenter (50 GB/s vs 3,350 GB/s), so the penalty is proportionally
        worse.

    As Patterson et al. note:
        "High FLOPS on a giant die does not necessarily mean high performance"
        for memory-bound workloads like LLM decode.

    This script generates a roofline plot comparing three hardware profiles
    and marks where prefill and decode sit on each roofline.

OUTPUT:
    Saves roofline_edge_vs_datacenter.png to the current directory.

Run:
    python 02_roofline_analysis.py
"""

import math
from dataclasses import dataclass
from typing import List

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — works on headless servers
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. HARDWARE PROFILES
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    """
    WHY we define hardware profiles explicitly:
        The roofline is entirely determined by two numbers: peak compute and
        peak memory bandwidth.  Everything else — architecture, cache hierarchy,
        instruction set — is abstracted away.  This is the power (and limitation)
        of the roofline model.

    All values are in base units (FLOPS/sec, bytes/sec) for clean math.
    """
    name: str
    peak_flops: float       # peak FLOPS/sec at the relevant precision
    peak_bandwidth: float   # peak memory bandwidth in bytes/sec
    precision_label: str    # e.g., "FP8", "INT8", "FP32"
    color: str              # for plotting
    linestyle: str          # for plotting

    @property
    def ridge_point(self) -> float:
        """
        The arithmetic intensity (FLOPS/byte) where compute and bandwidth
        ceilings intersect.  Below this, you're memory-bound.  Above, compute-bound.
        """
        return self.peak_flops / self.peak_bandwidth

    def achievable_flops(self, arithmetic_intensity: float) -> float:
        """
        Given an operation's arithmetic intensity, what's the max achievable
        performance on this hardware?

        This is the core roofline equation:
            perf = min(peak_flops, bandwidth * arithmetic_intensity)
        """
        return min(self.peak_flops, self.peak_bandwidth * arithmetic_intensity)


# WHY these specific hardware targets:
# - H100: The datacenter gold standard.  Sets the upper bound for what's possible.
# - Snapdragon 8 Elite NPU: Qualcomm's flagship edge AI accelerator.
#   This is what we're targeting in this portfolio.
# - Cortex-X4 CPU: The CPU core in Snapdragon 8 Elite.  Important because
#   many inference workloads fall back to CPU for unsupported ops.
#   Also shares the same LPDDR5 bandwidth with the NPU — they compete for it.

HARDWARE_PROFILES = [
    HardwareProfile(
        name="NVIDIA H100 (SXM)",
        peak_flops=3958e12,    # 3,958 TFLOPS FP8 (with sparsity)
        peak_bandwidth=3.35e12, # 3.35 TB/s HBM3e
        precision_label="FP8",
        color="#76b900",        # NVIDIA green
        linestyle="-",
    ),
    HardwareProfile(
        name="Snapdragon 8 Elite NPU",
        peak_flops=75e12,       # ~75 TOPS INT8
        peak_bandwidth=50e9,    # ~50 GB/s LPDDR5X (effective, shared)
        precision_label="INT8",
        color="#3253dc",         # Qualcomm blue
        linestyle="-",
    ),
    HardwareProfile(
        name="Cortex-X4 CPU",
        peak_flops=50e9,         # ~50 GFLOPS FP32 (single core, approximate)
        peak_bandwidth=50e9,     # ~50 GB/s shared LPDDR5X
        precision_label="FP32",
        color="#d4380d",          # ARM red
        linestyle="--",
    ),
]


# ---------------------------------------------------------------------------
# 2. WORKLOAD POINTS — where do prefill and decode actually sit?
# ---------------------------------------------------------------------------

@dataclass
class WorkloadPoint:
    """
    A specific workload characterized by its arithmetic intensity.

    WHY arithmetic intensity is the key metric:
        It captures the ratio of useful work (FLOPS) to data movement (bytes).
        This single number determines where a workload sits on the roofline,
        and therefore whether it's compute-bound or memory-bound.
    """
    name: str
    arithmetic_intensity: float  # FLOPS per byte
    marker: str                  # matplotlib marker
    description: str             # for the legend / annotation


# WHY these specific arithmetic intensity values:
#
# DECODE (batch=1, generating one token):
#   For a linear layer: y = W @ x
#     - W is (d_out, d_in), read once per token → d_out * d_in * bytes_per_param
#     - Compute: 2 * d_out * d_in FLOPS (multiply + add)
#     - AI = 2 * d_out * d_in / (d_out * d_in * bytes_per_param)
#          = 2 / bytes_per_param
#     FP16: AI = 2/2 = 1.0 FLOPS/byte
#     INT8: AI = 2/1 = 2.0 FLOPS/byte
#     INT4: AI = 2/0.5 = 4.0 FLOPS/byte
#
# PREFILL (seq_len=512 tokens processed in parallel):
#   Same weight matrix, but now: Y = W @ X  where X is (d_in, 512)
#     - W is still read once → d_out * d_in * bytes_per_param
#     - Compute: 2 * d_out * d_in * 512 FLOPS
#     - AI = 2 * 512 / bytes_per_param = 512 FLOPS/byte (FP16)
#   In practice, activations also need memory traffic, so real AI is lower,
#   but it's still 100-500x higher than decode.

WORKLOAD_POINTS = [
    WorkloadPoint(
        name="Decode (FP16, batch=1)",
        arithmetic_intensity=1.0,
        marker="v",
        description="Matrix-vector: read full weights for ONE token",
    ),
    WorkloadPoint(
        name="Decode (INT8, batch=1)",
        arithmetic_intensity=2.0,
        marker="v",
        description="INT8 doubles arithmetic intensity vs FP16",
    ),
    WorkloadPoint(
        name="Decode (INT4, batch=1)",
        arithmetic_intensity=4.0,
        marker="v",
        description="INT4 quadruples it — still deeply memory-bound",
    ),
    WorkloadPoint(
        name="Prefill (FP16, seq=512)",
        arithmetic_intensity=256.0,
        marker="^",
        description="Large matmul: weights amortized across 512 tokens",
    ),
    WorkloadPoint(
        name="Prefill (INT8, seq=512)",
        arithmetic_intensity=512.0,
        marker="^",
        description="INT8 prefill — approaching ridge on H100",
    ),
]


# ---------------------------------------------------------------------------
# 3. ROOFLINE PLOTTING
# ---------------------------------------------------------------------------

def plot_roofline(
    hardware_profiles: List[HardwareProfile],
    workload_points: List[WorkloadPoint],
    output_path: str = "roofline_edge_vs_datacenter.png",
) -> None:
    """
    Generate the roofline plot and save to PNG.

    WHY log-log axes:
        Arithmetic intensity spans 1 to 10,000+ FLOPS/byte.
        Performance spans 50 GFLOPS to 4,000 TFLOPS.
        Log-log makes the roofline a clean pair of straight lines and lets
        us see both edge and datacenter on the same plot.
    """
    fig, ax = plt.subplots(figsize=(14, 9))

    # X-axis range: arithmetic intensity from 0.1 to 100,000 FLOPS/byte
    ai_range = np.logspace(-1, 5, 1000)

    # --- Plot each hardware's roofline ---
    for hw in hardware_profiles:
        # The roofline: min(peak_flops, bandwidth * AI)
        # On log-log, this is two line segments meeting at the ridge point.
        roofline = np.array([hw.achievable_flops(ai) for ai in ai_range])

        ax.loglog(
            ai_range, roofline,
            color=hw.color, linestyle=hw.linestyle, linewidth=2.5,
            label=f"{hw.name} ({hw.precision_label})",
        )

        # Mark the ridge point with a subtle dot
        ridge_perf = hw.peak_flops
        ax.plot(
            hw.ridge_point, ridge_perf, "o",
            color=hw.color, markersize=8, zorder=5,
        )

        # Annotate ridge point
        ax.annotate(
            f"Ridge: {hw.ridge_point:.0f} ops/B",
            xy=(hw.ridge_point, ridge_perf),
            xytext=(hw.ridge_point * 2.5, ridge_perf * 0.45),
            fontsize=8, color=hw.color,
            arrowprops=dict(arrowstyle="->", color=hw.color, lw=0.8),
        )

    # --- Plot workload points on EACH roofline ---
    # WHY we plot each workload on each hardware:
    #   The SAME workload (same AI) achieves DIFFERENT performance on different
    #   hardware.  This is the whole point: the roofline shows the gap.
    for wp in workload_points:
        for hw in hardware_profiles:
            perf = hw.achievable_flops(wp.arithmetic_intensity)
            ax.plot(
                wp.arithmetic_intensity, perf,
                marker=wp.marker, color=hw.color,
                markersize=10, zorder=10,
                markeredgecolor="black", markeredgewidth=0.5,
            )

    # --- Add custom legend entries for workload types ---
    from matplotlib.lines import Line2D
    decode_legend = Line2D(
        [0], [0], marker="v", color="gray", linestyle="None",
        markersize=10, label="Decode workloads (batch=1)",
    )
    prefill_legend = Line2D(
        [0], [0], marker="^", color="gray", linestyle="None",
        markersize=10, label="Prefill workloads (seq=512)",
    )

    # --- Shade the memory-bound region for Snapdragon ---
    # WHY highlight this:  On edge, the memory-bound region extends MUCH
    # further to the right.  The Snapdragon's ridge point (~1500) means
    # almost ALL LLM operations are memory-bound, including prefill for
    # short prompts.
    snapdragon = hardware_profiles[1]
    ax.axvspan(
        0.1, snapdragon.ridge_point,
        alpha=0.05, color=snapdragon.color,
        label=f"Memory-bound zone ({snapdragon.name})",
    )

    # --- Annotate key insight ---
    ax.annotate(
        "ALL decode workloads are\nmemory-bound on ALL platforms",
        xy=(2.0, hardware_profiles[0].achievable_flops(2.0)),
        xytext=(0.2, 1e12),
        fontsize=10, fontweight="bold", color="#333333",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
    )

    # --- Formatting ---
    ax.set_xlabel("Arithmetic Intensity (FLOPS / Byte)", fontsize=13)
    ax.set_ylabel("Achievable Performance (FLOPS/sec)", fontsize=13)
    ax.set_title(
        "Roofline Model: Edge vs. Datacenter for LLM Inference\n"
        '"High FLOPS on a giant die does not necessarily mean high performance" — Patterson et al.',
        fontsize=13, pad=15,
    )

    # Add secondary y-axis labels for human readability
    ax.set_ylim(1e9, 1e14)
    ax.set_xlim(0.1, 1e5)

    # Custom y-tick labels
    ytick_labels = {
        1e9: "1 GFLOPS", 1e10: "10 GFLOPS", 1e11: "100 GFLOPS",
        1e12: "1 TFLOPS", 1e13: "10 TFLOPS", 1e14: "100 TFLOPS",
    }
    ax.set_yticks(list(ytick_labels.keys()))
    ax.set_yticklabels(list(ytick_labels.values()))

    ax.grid(True, which="both", alpha=0.2)
    ax.legend(
        handles=list(ax.get_legend_handles_labels()[0]) + [decode_legend, prefill_legend],
        labels=[l for l in ax.get_legend_handles_labels()[1]] + [
            "Decode workloads (batch=1)", "Prefill workloads (seq=512)"
        ],
        loc="upper left", fontsize=9,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"  [Saved plot to: {output_path}]")
    plt.close()


# ---------------------------------------------------------------------------
# 4. ANALYSIS — print the numbers that tell the story
# ---------------------------------------------------------------------------

def print_analysis(
    hardware_profiles: List[HardwareProfile],
    workload_points: List[WorkloadPoint],
) -> None:
    """Print detailed analysis of each workload on each hardware."""

    print()
    print("=" * 78)
    print("   ROOFLINE ANALYSIS: Where Do LLM Workloads Sit?")
    print("=" * 78)

    # --- Hardware overview ---
    print()
    print("HARDWARE PROFILES:")
    print(f"  {'Platform':<30} {'Peak Compute':>15} {'Bandwidth':>12} {'Ridge Point':>14}")
    print(f"  {'-'*30} {'-'*15} {'-'*12} {'-'*14}")
    for hw in hardware_profiles:
        # Format peak compute with appropriate unit
        if hw.peak_flops >= 1e12:
            compute_str = f"{hw.peak_flops / 1e12:.0f} TFLOPS"
        else:
            compute_str = f"{hw.peak_flops / 1e9:.0f} GFLOPS"

        if hw.peak_bandwidth >= 1e12:
            bw_str = f"{hw.peak_bandwidth / 1e12:.2f} TB/s"
        else:
            bw_str = f"{hw.peak_bandwidth / 1e9:.0f} GB/s"

        print(f"  {hw.name:<30} {compute_str:>15} {bw_str:>12} {hw.ridge_point:>11.0f} op/B")

    # --- Workload analysis ---
    print()
    print()
    print("WORKLOAD PERFORMANCE (achievable FLOPS/sec on each platform):")
    print()

    for wp in workload_points:
        print(f"  {wp.name}  (AI = {wp.arithmetic_intensity:.1f} FLOPS/byte)")
        print(f"    {wp.description}")

        for hw in hardware_profiles:
            perf = hw.achievable_flops(wp.arithmetic_intensity)
            utilization = perf / hw.peak_flops * 100

            if perf >= 1e12:
                perf_str = f"{perf / 1e12:.1f} TFLOPS"
            elif perf >= 1e9:
                perf_str = f"{perf / 1e9:.1f} GFLOPS"
            else:
                perf_str = f"{perf / 1e6:.1f} MFLOPS"

            bound = "MEMORY-BOUND" if wp.arithmetic_intensity < hw.ridge_point else "COMPUTE-BOUND"
            gap = hw.ridge_point / wp.arithmetic_intensity if wp.arithmetic_intensity < hw.ridge_point else 1.0

            print(f"    {hw.name:<30} → {perf_str:>12} ({utilization:5.2f}% of peak)  [{bound}]")
            if gap > 1:
                print(f"      {'':30}   {gap:.0f}x below ridge → need {gap:.0f}x more bandwidth (or {gap:.0f}x less data)")

        print()

    # --- The punchline ---
    print("-" * 78)
    print("KEY INSIGHT — WHY THE ROOFLINE MATTERS FOR QUALCOMM:")
    print("-" * 78)
    print()
    print("  1. LLM decode is memory-bound on EVERY platform.")
    print("     Even on an H100 with 3.35 TB/s, decode barely uses 0.05% of compute.")
    print()
    print("  2. The Snapdragon NPU has 75 TOPS of compute but only 50 GB/s bandwidth.")
    print("     Its ridge point (~1500 ops/byte) is so high that almost nothing")
    print("     in LLM inference is compute-bound on it.")
    print()
    print("  3. Quantization moves workloads RIGHT along the x-axis:")
    print("     FP16 → INT8 doubles AI (1 → 2), INT4 quadruples it (1 → 4).")
    print("     On the memory-bound slope, this directly translates to 2x or 4x speedup.")
    print()
    print("  4. This is why Qualcomm invests heavily in INT4/INT8 support on the NPU:")
    print("     It's the most effective lever for improving decode throughput")
    print("     when you're bandwidth-starved.")
    print()
    print('  As Patterson et al. wrote:')
    print('    "High FLOPS on a giant die does not necessarily mean high performance"')
    print('    for the workloads that matter most in real-time edge inference.')
    print()


# ---------------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------------

def main():
    print("=" * 78)
    print("   ROOFLINE MODEL: Edge vs. Datacenter for LLM Inference")
    print("=" * 78)
    print()
    print("The roofline model reveals whether a workload is limited by compute")
    print("or by memory bandwidth.  For LLM inference, this distinction is")
    print("everything — it determines which optimizations actually help.")
    print()

    # Generate the plot
    print("Generating roofline plot...")
    output_path = "00_foundations/roofline_edge_vs_datacenter.png"
    plot_roofline(HARDWARE_PROFILES, WORKLOAD_POINTS, output_path=output_path)
    print()

    # Print the numerical analysis
    print_analysis(HARDWARE_PROFILES, WORKLOAD_POINTS)


if __name__ == "__main__":
    main()
