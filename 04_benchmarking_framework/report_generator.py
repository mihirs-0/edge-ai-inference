#!/usr/bin/env python3
"""
report_generator.py — Automated Benchmark Report Generator
===========================================================

Automation is key — the JD explicitly mentions "developing automation."
This generates reports that an OEM engineer can act on.

Why automation?
    Manual report generation is:
      1. Slow — an engineer spends hours formatting tables
      2. Error-prone — copy-paste mistakes in numbers
      3. Inconsistent — different people emphasize different things

    This script takes structured benchmark results (JSON) and produces:
      - A markdown summary table (for documentation/PRs)
      - Key findings (what's the bottleneck?)
      - Cross-quantization comparison (which precision is best?)
      - A concrete recommendation (which model-precision pair to deploy?)

    The output is designed for Qualcomm's OEM partners: engineers who need
    to decide "which model, at what precision, for my device?"

Design:
    - Input: JSON from benchmark_harness.py (or any structured results)
    - Output: Markdown to stdout (pipe to file for docs)
    - Modular: each report section is a separate method, easy to extend
    - No external deps: just Python standard library + our data structures

Author: Mihir
"""

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Report Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ModelVariant:
    """
    A single model configuration being benchmarked.

    Why a separate data structure? Because we often compare the SAME model
    at different quantization levels. Each variant is one row in the
    comparison table.
    """
    name: str
    precision: str                      # "FP16", "INT8", "INT4", "INT4-GPTQ", etc.
    size_mb: float                      # Model size on disk
    tokens_per_second: float            # Decode throughput
    ttft_ms: float                      # Time to first token
    peak_memory_mb: float               # Peak memory during inference
    tokens_per_second_per_watt: float   # Efficiency
    perplexity: float                   # Quality score
    bandwidth_utilization_pct: float    # % of theoretical bandwidth used
    fits_in_memory: bool                # Does it fit in the device's AI budget?

    @property
    def quality_efficiency_score(self) -> float:
        """
        Composite score: throughput * (1/perplexity).

        Why this formula? Because we want to maximize throughput while
        minimizing quality loss. A model with 20 tok/s and perplexity 9
        scores higher than one with 10 tok/s and perplexity 8.5 — because
        the quality difference is marginal but the speed difference matters
        for user experience.
        """
        if self.perplexity <= 0:
            return 0.0
        return self.tokens_per_second / self.perplexity


@dataclass
class DeviceConstraints:
    """Hardware constraints for the target device."""
    device_name: str
    memory_budget_mb: float
    bandwidth_gbps: float
    sustained_power_w: float
    ttft_target_ms: float = 500.0
    throughput_target_tok_s: float = 10.0


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class ReportGenerator:
    """
    Generates structured benchmark reports from measurement data.

    Architecture:
        generator = ReportGenerator(variants, device_constraints)
        generator.generate_full_report()

    Why not just print()? Because:
      1. Structured generation allows output format flexibility (Markdown, HTML, JSON)
      2. Each section can be generated independently for partial reports
      3. The analysis logic (finding binding constraints, ranking models) is
         reusable beyond just printing
    """

    def __init__(
        self,
        variants: List[ModelVariant],
        device: DeviceConstraints,
    ):
        self.variants = sorted(variants, key=lambda v: v.tokens_per_second, reverse=True)
        self.device = device
        self._report_lines: List[str] = []

    def _emit(self, line: str = "") -> None:
        """Add a line to the report buffer and print it."""
        self._report_lines.append(line)
        print(line)

    # ----- Section 1: Header -----

    def _generate_header(self) -> None:
        """Report header with metadata."""
        self._emit("=" * 78)
        self._emit(f"  EDGE AI INFERENCE BENCHMARK REPORT")
        self._emit("=" * 78)
        self._emit(f"  Device:       {self.device.device_name}")
        self._emit(f"  Memory:       {self.device.memory_budget_mb:.0f} MB available for AI")
        self._emit(f"  Bandwidth:    {self.device.bandwidth_gbps:.1f} GB/s")
        self._emit(f"  Power:        {self.device.sustained_power_w:.1f} W sustained")
        self._emit(f"  Generated:    {time.strftime('%Y-%m-%d %H:%M:%S')}")
        self._emit(f"  Variants:     {len(self.variants)} model configurations tested")
        self._emit("=" * 78)

    # ----- Section 2: Summary Table -----

    def _generate_summary_table(self) -> None:
        """
        Markdown-formatted comparison table across all variants.

        Why Markdown? Because:
          - It renders in GitHub PRs, Confluence, Notion
          - It's human-readable even as plain text
          - OEM engineers can copy-paste into their own docs
        """
        self._emit("")
        self._emit("## Summary Table")
        self._emit("")

        # Header
        cols = [
            ("Model/Precision", 28),
            ("tok/s", 8),
            ("TTFT(ms)", 10),
            ("Mem(MB)", 9),
            ("tok/s/W", 9),
            ("PPL", 7),
            ("BW%", 6),
            ("Fits?", 6),
        ]

        header = "| " + " | ".join(f"{name:<{width}}" for name, width in cols) + " |"
        separator = "| " + " | ".join("-" * width for _, width in cols) + " |"

        self._emit(header)
        self._emit(separator)

        for v in self.variants:
            fits_str = "YES" if v.fits_in_memory else "NO"
            row = (
                f"| {v.name + ' ' + v.precision:<28} "
                f"| {v.tokens_per_second:>8.1f} "
                f"| {v.ttft_ms:>10.1f} "
                f"| {v.peak_memory_mb:>9.0f} "
                f"| {v.tokens_per_second_per_watt:>9.2f} "
                f"| {v.perplexity:>7.2f} "
                f"| {v.bandwidth_utilization_pct:>5.1f} "
                f"| {fits_str:>5} |"
            )
            self._emit(row)

        self._emit("")

    # ----- Section 3: Key Findings -----

    def _generate_key_findings(self) -> None:
        """
        Identify and explain the key findings from the benchmark.

        This is the most valuable part of the report. Raw numbers are useless
        without interpretation. We answer:
          - What's the binding constraint for each variant?
          - Which variants are even viable (fit in memory)?
          - Where's the quality-speed Pareto frontier?
        """
        self._emit("## Key Findings")
        self._emit("")

        # Finding 1: Which variants fit in memory?
        viable = [v for v in self.variants if v.fits_in_memory]
        non_viable = [v for v in self.variants if not v.fits_in_memory]

        self._emit(f"### 1. Memory Feasibility")
        self._emit(f"   Device has {self.device.memory_budget_mb:.0f} MB available for AI workloads.")
        self._emit(f"   {len(viable)} of {len(self.variants)} variants fit in memory.")
        if non_viable:
            self._emit(f"   Eliminated:")
            for v in non_viable:
                overshoot = v.peak_memory_mb - self.device.memory_budget_mb
                self._emit(f"     - {v.name} {v.precision}: {v.peak_memory_mb:.0f} MB "
                          f"(exceeds budget by {overshoot:.0f} MB)")
        self._emit("")

        # Finding 2: Throughput vs target
        self._emit(f"### 2. Throughput Analysis")
        self._emit(f"   Target: {self.device.throughput_target_tok_s:.0f} tok/s for smooth UX.")
        meets_target = [v for v in viable if v.tokens_per_second >= self.device.throughput_target_tok_s]
        if meets_target:
            self._emit(f"   {len(meets_target)} viable variant(s) meet the throughput target:")
            for v in meets_target:
                self._emit(f"     - {v.name} {v.precision}: {v.tokens_per_second:.1f} tok/s")
        else:
            self._emit(f"   WARNING: No viable variant meets the throughput target!")
            if viable:
                best = max(viable, key=lambda v: v.tokens_per_second)
                self._emit(f"   Best available: {best.name} {best.precision} "
                          f"at {best.tokens_per_second:.1f} tok/s")
        self._emit("")

        # Finding 3: TTFT analysis
        self._emit(f"### 3. Time to First Token")
        self._emit(f"   Target: {self.device.ttft_target_ms:.0f} ms for responsive UX.")
        for v in viable:
            status = "PASS" if v.ttft_ms <= self.device.ttft_target_ms else "FAIL"
            self._emit(f"     - {v.name} {v.precision}: {v.ttft_ms:.0f} ms [{status}]")
        self._emit("")

        # Finding 4: Binding constraint identification
        self._emit(f"### 4. Binding Constraints")
        for v in viable:
            constraints = []

            # Is it bandwidth-limited?
            if v.bandwidth_utilization_pct > 70:
                constraints.append(f"bandwidth ({v.bandwidth_utilization_pct:.0f}% utilized)")

            # Is it memory-limited?
            mem_utilization = v.peak_memory_mb / self.device.memory_budget_mb * 100
            if mem_utilization > 80:
                constraints.append(f"memory ({mem_utilization:.0f}% of budget)")

            # Is it thermally limited?
            if v.tokens_per_second_per_watt < 2.0:
                constraints.append(f"power efficiency ({v.tokens_per_second_per_watt:.2f} tok/s/W)")

            if constraints:
                self._emit(f"   {v.name} {v.precision}: limited by {', '.join(constraints)}")
            else:
                self._emit(f"   {v.name} {v.precision}: no binding constraints (headroom available)")
        self._emit("")

    # ----- Section 4: Quantization Comparison -----

    def _generate_quantization_comparison(self) -> None:
        """
        Compare the same model across quantization levels.

        This is the core trade-off analysis for edge deployment:
        how much quality do we lose for how much speed do we gain?

        The comparison uses FP16 as the baseline (100% quality, 100% memory)
        and shows each quantization level as a percentage.
        """
        self._emit("## Quantization Comparison")
        self._emit("")

        # Group by model name (strip precision)
        model_groups: Dict[str, List[ModelVariant]] = {}
        for v in self.variants:
            # Assume model name is everything before the precision
            base_name = v.name
            if base_name not in model_groups:
                model_groups[base_name] = []
            model_groups[base_name].append(v)

        for model_name, variants in model_groups.items():
            self._emit(f"### {model_name}")

            # Use highest-precision variant as baseline
            precision_order = {"FP32": 0, "FP16": 1, "INT8": 2, "INT4": 3, "INT4-GPTQ": 3, "INT3": 4}
            variants.sort(key=lambda v: precision_order.get(v.precision, 5))
            baseline = variants[0]

            self._emit(f"   Baseline: {baseline.precision} "
                       f"(tok/s={baseline.tokens_per_second:.1f}, "
                       f"PPL={baseline.perplexity:.2f}, "
                       f"Mem={baseline.peak_memory_mb:.0f}MB)")
            self._emit("")

            # Comparison table
            self._emit(f"   {'Precision':<12} {'Speed':>8} {'Speedup':>9} "
                       f"{'PPL':>7} {'Degrad':>8} {'Memory':>8} {'Savings':>9}")
            self._emit(f"   {'-'*12} {'-'*8} {'-'*9} {'-'*7} {'-'*8} {'-'*8} {'-'*9}")

            for v in variants:
                speedup = v.tokens_per_second / baseline.tokens_per_second if baseline.tokens_per_second > 0 else 0
                ppl_degradation = ((v.perplexity - baseline.perplexity) / baseline.perplexity * 100)
                mem_savings = ((baseline.peak_memory_mb - v.peak_memory_mb) / baseline.peak_memory_mb * 100)

                self._emit(
                    f"   {v.precision:<12} "
                    f"{v.tokens_per_second:>7.1f}x "
                    f"{speedup:>8.2f}x "
                    f"{v.perplexity:>7.2f} "
                    f"{ppl_degradation:>+7.1f}% "
                    f"{v.peak_memory_mb:>7.0f}M "
                    f"{mem_savings:>+8.1f}%"
                )

            self._emit("")

            # Identify sweet spot
            viable_variants = [v for v in variants if v.fits_in_memory]
            if viable_variants:
                # Best quality-efficiency score among viable variants
                best = max(viable_variants, key=lambda v: v.quality_efficiency_score)
                self._emit(f"   Sweet spot: {best.precision} — best trade-off of speed "
                          f"({best.tokens_per_second:.1f} tok/s) vs quality "
                          f"(PPL {best.perplexity:.2f})")
            else:
                self._emit(f"   WARNING: No variant fits in device memory! "
                          f"Need more aggressive quantization or a smaller model.")
            self._emit("")

    # ----- Section 5: Recommendation -----

    def _generate_recommendation(self) -> None:
        """
        Provide a concrete, actionable recommendation.

        This is what the OEM engineer actually needs: a clear answer to
        "which model and precision should I ship?"

        The recommendation considers:
          1. Memory feasibility (must fit)
          2. Throughput target (must meet UX requirement)
          3. Quality (must not degrade too much)
          4. Efficiency (battery life impact)
        """
        self._emit("## Recommendation")
        self._emit("")

        viable = [v for v in self.variants if v.fits_in_memory]

        if not viable:
            self._emit("   RECOMMENDATION: NONE of the tested variants fit in device memory.")
            self._emit("   Action items:")
            self._emit("     1. Test smaller model architectures (3B, 1B)")
            self._emit("     2. Explore more aggressive quantization (INT3, INT2)")
            self._emit("     3. Consider hybrid inference (split across edge + cloud)")
            self._emit("     4. Explore KV cache compression (GQA, MQA, sliding window)")
            self._emit("")
            return

        # Score each viable variant
        scored = []
        for v in viable:
            score = 0.0

            # Throughput score: bonus for exceeding target, penalty for missing
            if v.tokens_per_second >= self.device.throughput_target_tok_s:
                score += 30  # Meets target: big bonus
                score += min(10, (v.tokens_per_second - self.device.throughput_target_tok_s) * 2)
            else:
                score += (v.tokens_per_second / self.device.throughput_target_tok_s) * 20

            # TTFT score: bonus for fast response
            if v.ttft_ms <= self.device.ttft_target_ms:
                score += 20
            else:
                score += max(0, 20 - (v.ttft_ms - self.device.ttft_target_ms) / 50)

            # Quality score: lower perplexity = higher score
            # Baseline: PPL 8.5 = 20 points, PPL 12 = 0 points
            quality_score = max(0, 20 - (v.perplexity - 8.0) * 5)
            score += quality_score

            # Efficiency score: higher tok/s/W = higher score
            score += min(15, v.tokens_per_second_per_watt * 3)

            # Memory headroom: bonus for not being at the limit
            mem_headroom = 1 - (v.peak_memory_mb / self.device.memory_budget_mb)
            score += max(0, mem_headroom * 15)

            scored.append((v, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        winner, winner_score = scored[0]

        self._emit(f"   RECOMMENDED: {winner.name} at {winner.precision}")
        self._emit(f"   Score: {winner_score:.1f}/100")
        self._emit("")
        self._emit(f"   Why this choice:")
        self._emit(f"     Throughput:  {winner.tokens_per_second:.1f} tok/s "
                  f"({'meets' if winner.tokens_per_second >= self.device.throughput_target_tok_s else 'BELOW'} "
                  f"{self.device.throughput_target_tok_s:.0f} tok/s target)")
        self._emit(f"     TTFT:        {winner.ttft_ms:.0f} ms "
                  f"({'meets' if winner.ttft_ms <= self.device.ttft_target_ms else 'ABOVE'} "
                  f"{self.device.ttft_target_ms:.0f} ms target)")
        self._emit(f"     Quality:     PPL {winner.perplexity:.2f} "
                  f"(baseline ~8.5)")
        self._emit(f"     Memory:      {winner.peak_memory_mb:.0f} MB "
                  f"({winner.peak_memory_mb/self.device.memory_budget_mb*100:.0f}% of budget)")
        self._emit(f"     Efficiency:  {winner.tokens_per_second_per_watt:.2f} tok/s/W")
        self._emit("")

        if len(scored) > 1:
            runner_up, ru_score = scored[1]
            self._emit(f"   Runner-up: {runner_up.name} at {runner_up.precision} "
                      f"(score: {ru_score:.1f}/100)")
            self._emit("")

        # Action items
        self._emit(f"   Next steps:")
        if winner.tokens_per_second < self.device.throughput_target_tok_s:
            self._emit(f"     - Throughput below target. Explore speculative decoding or NPU offload.")
        if winner.bandwidth_utilization_pct > 70:
            self._emit(f"     - Bandwidth utilization at {winner.bandwidth_utilization_pct:.0f}%. "
                      f"Further gains require more aggressive quantization or architecture changes.")
        if winner.peak_memory_mb > self.device.memory_budget_mb * 0.8:
            self._emit(f"     - Memory usage at {winner.peak_memory_mb/self.device.memory_budget_mb*100:.0f}% "
                      f"of budget. Limited headroom for longer context.")
        self._emit(f"     - Validate quality on target use case (chat, summarization, code).")
        self._emit(f"     - Profile on actual hardware (QRD board) to confirm simulated results.")
        self._emit("")

    # ----- Section 6: Markdown output -----

    def _generate_footer(self) -> None:
        """Report footer."""
        self._emit("=" * 78)
        self._emit(f"  Report generated by edge-ai-inference benchmark framework")
        self._emit(f"  https://github.com/mihir/edge-ai-inference")
        self._emit("=" * 78)

    # ----- Public API -----

    def generate_full_report(self) -> str:
        """
        Generate the complete benchmark report.

        Returns the full report as a string (also prints to stdout).
        """
        self._report_lines = []

        self._generate_header()
        self._emit("")
        self._generate_summary_table()
        self._generate_key_findings()
        self._generate_quantization_comparison()
        self._generate_recommendation()
        self._generate_footer()

        return "\n".join(self._report_lines)

    def generate_json_report(self) -> str:
        """
        Generate a machine-readable JSON report.

        Why both Markdown and JSON? Because:
          - Markdown is for humans (engineers, PMs, OEM partners)
          - JSON is for automation (CI/CD, dashboards, regression tracking)
        """
        report = {
            "device": asdict(self.device),
            "variants": [asdict(v) for v in self.variants],
            "analysis": {
                "viable_count": sum(1 for v in self.variants if v.fits_in_memory),
                "total_count": len(self.variants),
                "best_throughput": max(v.tokens_per_second for v in self.variants),
                "best_efficiency": max(v.tokens_per_second_per_watt for v in self.variants),
                "best_quality": min(v.perplexity for v in self.variants),
            },
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return json.dumps(report, indent=2)


# ---------------------------------------------------------------------------
# Demo: Generate a report from synthetic benchmark data
# ---------------------------------------------------------------------------

def create_synthetic_data() -> Tuple[List[ModelVariant], DeviceConstraints]:
    """
    Create synthetic benchmark data for demo purposes.

    These numbers are calibrated to be realistic for a 7B model on
    Snapdragon 8 Elite-class hardware. They're not measurements —
    they're educated estimates based on published benchmarks and
    the memory bandwidth analysis from Module 01.

    Why synthetic? Because this script should run standalone without
    requiring an actual model or hardware. The structure matters more
    than the exact numbers for demonstrating the report format.
    """

    # Device: Snapdragon 8 Elite (simulated)
    device = DeviceConstraints(
        device_name="Snapdragon 8 Elite (simulated)",
        memory_budget_mb=6144,          # 6 GB for AI
        bandwidth_gbps=51.2,            # LPDDR5
        sustained_power_w=5.0,          # Thermal envelope
        ttft_target_ms=500.0,           # UX requirement
        throughput_target_tok_s=10.0,   # Minimum for smooth text
    )

    # Model variants: same 7B architecture at different precisions
    # Values based on: model_bytes / bandwidth = theoretical_min_latency_per_token
    variants = [
        ModelVariant(
            name="LLaMA-7B",
            precision="FP16",
            size_mb=14000,              # 7B * 2 bytes = 14 GB
            tokens_per_second=3.6,      # 14GB / 51.2 GB/s = 273ms/tok ~= 3.6 tok/s
            ttft_ms=850,                # Compute-heavy prefill
            peak_memory_mb=16500,       # 14GB weights + 2.5GB KV cache + activations
            tokens_per_second_per_watt=0.72,
            perplexity=8.50,            # Baseline quality
            bandwidth_utilization_pct=98,  # Nearly bandwidth-saturated
            fits_in_memory=False,       # 16.5 GB > 6 GB budget
        ),
        ModelVariant(
            name="LLaMA-7B",
            precision="INT8",
            size_mb=7000,               # 7B * 1 byte = 7 GB
            tokens_per_second=7.1,      # 7GB / 51.2 GB/s ~= 7.3 tok/s theoretical
            ttft_ms=520,                # Faster compute at INT8
            peak_memory_mb=8800,        # 7GB weights + 1.8GB KV/activations
            tokens_per_second_per_watt=1.42,
            perplexity=8.62,            # Slight quality loss
            bandwidth_utilization_pct=97,
            fits_in_memory=False,       # 8.8 GB > 6 GB budget
        ),
        ModelVariant(
            name="LLaMA-7B",
            precision="INT4",
            size_mb=3500,               # 7B * 0.5 bytes = 3.5 GB
            tokens_per_second=12.8,     # 3.5GB / 51.2 GB/s ~= 14.6 tok/s theoretical
            ttft_ms=310,                # Much faster prefill
            peak_memory_mb=4800,        # 3.5GB weights + 1.3GB KV/activations
            tokens_per_second_per_watt=2.56,
            perplexity=8.82,            # Acceptable quality loss
            bandwidth_utilization_pct=87,
            fits_in_memory=True,        # 4.8 GB < 6 GB budget
        ),
        ModelVariant(
            name="LLaMA-7B",
            precision="INT4-GPTQ",
            size_mb=3500,
            tokens_per_second=13.5,     # GPTQ has slightly better cache locality
            ttft_ms=295,
            peak_memory_mb=4600,        # Slightly tighter packing
            tokens_per_second_per_watt=2.70,
            perplexity=8.78,            # GPTQ calibration helps quality
            bandwidth_utilization_pct=92,
            fits_in_memory=True,
        ),
        ModelVariant(
            name="LLaMA-3B",
            precision="INT4",
            size_mb=1750,               # 3B * 0.5 bytes = 1.75 GB
            tokens_per_second=25.6,     # Much faster — smaller model
            ttft_ms=140,                # Very fast prefill
            peak_memory_mb=2400,        # Plenty of headroom
            tokens_per_second_per_watt=5.12,
            perplexity=10.20,           # Higher PPL — less capable model
            bandwidth_utilization_pct=87,
            fits_in_memory=True,
        ),
        ModelVariant(
            name="Phi-3-mini",
            precision="INT4",
            size_mb=2100,               # 3.8B * 0.5 bytes
            tokens_per_second=21.3,
            ttft_ms=165,
            peak_memory_mb=2900,
            tokens_per_second_per_watt=4.26,
            perplexity=9.50,            # Better than LLaMA-3B despite similar size
            bandwidth_utilization_pct=87,
            fits_in_memory=True,
        ),
    ]

    return variants, device


def main():
    """
    Standalone demo: generate a benchmark report from synthetic data.

    This demonstrates:
      1. The report format (what an OEM engineer would see)
      2. The analysis logic (binding constraint identification)
      3. The recommendation engine (which model to deploy)
    """
    print("\n" + "=" * 78)
    print("  REPORT GENERATOR — STANDALONE DEMO")
    print("  Generating a benchmark report from synthetic data")
    print("=" * 78)

    # Create synthetic data
    print("\n  Creating synthetic benchmark data...")
    print("  (6 model variants: LLaMA-7B at FP16/INT8/INT4/INT4-GPTQ,")
    print("   LLaMA-3B at INT4, Phi-3-mini at INT4)")
    print("  Target device: Snapdragon 8 Elite with 6 GB AI memory budget")

    variants, device = create_synthetic_data()

    # Generate report
    print("\n" + "-" * 78)
    print("  BEGINNING REPORT OUTPUT")
    print("-" * 78 + "\n")

    generator = ReportGenerator(variants, device)
    report_text = generator.generate_full_report()

    # Also generate JSON report
    print("\n" + "-" * 78)
    print("  JSON REPORT (excerpt)")
    print("-" * 78)
    json_report = generator.generate_json_report()
    json_data = json.loads(json_report)
    excerpt = {
        "device": json_data["device"]["device_name"],
        "analysis": json_data["analysis"],
        "timestamp": json_data["timestamp"],
    }
    print(json.dumps(excerpt, indent=2))

    # Save report
    output_dir = os.path.dirname(__file__)
    report_path = os.path.join(output_dir, "sample_report.md")
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"\n  Report saved to: {report_path}")

    print("\n" + "=" * 78)
    print("  KEY INSIGHT:")
    print("  This report answers the question every OEM engineer asks:")
    print("  'Which model, at what precision, should I put on my device?'")
    print("  ")
    print("  The answer isn't always the fastest model — it's the best TRADE-OFF")
    print("  of speed, quality, memory, and power for the target device.")
    print("  Automating this analysis turns a multi-day investigation into")
    print("  a single command.")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
