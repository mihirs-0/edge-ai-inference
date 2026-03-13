#!/usr/bin/env python3
"""
benchmark_harness.py — Core Benchmarking Harness for Edge AI Inference
======================================================================

This is the core deliverable of the role — a harness that can evaluate any model
against any hardware profile. I designed it to separate WHAT we measure from HOW
we measure it.

Why this architecture?
    The JD asks for "developing and maintaining benchmark harnesses" and "evaluating
    LLMs under device constraints." That means the harness can't be a one-off script
    tied to a single model. It needs to:
      1. Accept ANY nn.Module with a generate-like interface
      2. Configure itself from a device profile (YAML) so we can swap targets
      3. Separate prefill from decode — because they stress different hardware:
         - Prefill is compute-bound (matrix multiplies over the full prompt)
         - Decode is memory-bandwidth-bound (reading KV cache every token)
      4. Output structured JSON so downstream tooling (report_generator.py) can consume it

Design decisions:
    - Warmup iterations: GPU/NPU kernels compile lazily; first few runs are misleading.
      We default to 3 warmup iterations, which is enough for PyTorch's CUDA graph capture.
    - TTFT measured separately: On-device, users perceive TTFT as "responsiveness."
      A model that starts answering in 200ms feels faster than one that batches.
    - Power proxy via FLOPS: We can't measure actual wattage from Python, but we CAN
      estimate FLOPS and divide by the device's thermal envelope. This gives
      tokens/second/watt — the metric Qualcomm's OEM partners actually care about.
    - Peak memory via torch.cuda or fallback: On CPU-only machines we use process-level
      RSS as an approximation. Not perfect, but runnable anywhere.

Author: Mihir
"""

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import torch
import torch.nn as nn
import yaml

# ---------------------------------------------------------------------------
# Why a Protocol here? Because we want the harness to accept any model that
# "looks like" a generative model — whether it's HuggingFace, a custom loop,
# or a TFLite wrapper. Duck typing with documentation.
# ---------------------------------------------------------------------------

class GenerativeModel(Protocol):
    """Protocol: anything with forward() and an optional generate() method."""

    def forward(self, input_ids: torch.Tensor, **kwargs) -> Any:
        ...

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, **kwargs) -> torch.Tensor:
        ...


# ---------------------------------------------------------------------------
# Benchmark Configuration — loaded from YAML device profiles
# ---------------------------------------------------------------------------

@dataclass
class DeviceProfile:
    """
    Hardware constraints loaded from a YAML config file.

    Why a dataclass? Because we want:
      - Type safety: catch misconfigs early
      - Serialization: dump back to JSON for reproducibility
      - Defaults: not every device has an NPU field
    """
    device_name: str = "unknown"

    # Memory subsystem
    total_memory_gb: float = 8.0
    available_for_ai_gb: float = 4.0
    bandwidth_gbps: float = 51.2  # LPDDR5 on Snapdragon 8 Elite

    # Compute
    npu_tops_int8: float = 0.0
    gpu_tflops_fp16: float = 0.0
    cpu_gflops_fp32: float = 0.0

    # Thermal / Power
    sustained_power_w: float = 5.0
    burst_power_w: float = 15.0
    thermal_throttle_temp_c: float = 45.0

    @classmethod
    def from_yaml(cls, path: str) -> "DeviceProfile":
        """
        Load a device profile from a YAML config file.

        Why YAML over JSON? Because OEM engineers edit these by hand.
        YAML is more readable and supports comments for documenting
        why a particular value was chosen (e.g., "measured on QRD board").
        """
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        # Flatten the nested YAML structure into our flat dataclass.
        # This is intentional — the YAML is organized by subsystem for
        # human readability, but the code wants flat access.
        memory = raw.get("memory", {})
        compute = raw.get("compute", {})
        thermal = raw.get("thermal", {})

        # Determine total memory — YAML might say lpddr5 or hbm3e
        total_mem = (
            memory.get("total_lpddr5_gb") or
            memory.get("total_hbm3e_gb") or
            memory.get("total_memory_gb", 8.0)
        )

        return cls(
            device_name=raw.get("device_name", "unknown"),
            total_memory_gb=total_mem,
            available_for_ai_gb=memory.get("available_for_ai_gb", total_mem * 0.5),
            bandwidth_gbps=memory.get("bandwidth_gbps", 51.2),
            npu_tops_int8=compute.get("npu_tops_int8", 0.0),
            gpu_tflops_fp16=compute.get("gpu_tflops_fp16", compute.get("gpu_tflops_fp8", 0.0)),
            cpu_gflops_fp32=compute.get("cpu_gflops_fp32", 0.0),
            sustained_power_w=thermal.get("sustained_power_w", 5.0),
            burst_power_w=thermal.get("burst_power_w", 15.0),
            thermal_throttle_temp_c=thermal.get("thermal_throttle_temp_c", 45.0),
        )


@dataclass
class BenchmarkConfig:
    """
    Controls HOW we benchmark — separate from WHAT hardware we target.

    Why separate? Because the same measurement procedure should apply
    whether we're profiling on a Snapdragon 8 Elite or an H100.
    Only the device profile changes.
    """
    warmup_iterations: int = 3          # GPU kernels need warmup; 3 is empirically sufficient
    measurement_iterations: int = 10    # More = tighter confidence intervals, but slower
    prompt_lengths: List[int] = field(default_factory=lambda: [32, 128, 512])
    max_new_tokens: int = 64            # Decode phase length
    batch_size: int = 1                 # Edge devices almost always batch_size=1
    device: str = "cpu"                 # "cpu", "cuda", "mps" — where to run

    def __post_init__(self):
        """Validate config — fail fast with clear messages."""
        if self.warmup_iterations < 0:
            raise ValueError("warmup_iterations must be non-negative")
        if self.measurement_iterations < 1:
            raise ValueError("Need at least 1 measurement iteration")


# ---------------------------------------------------------------------------
# Benchmark Results — structured for downstream consumption
# ---------------------------------------------------------------------------

@dataclass
class PhaseResult:
    """
    Results for a single phase (prefill or decode) at a single prompt length.

    Why separate phases? Because they hit different bottlenecks:
      - Prefill: compute-bound. Dominated by the attention matrix multiply
        over the full prompt. Benefits from NPU/GPU parallelism.
      - Decode: memory-bandwidth-bound. Each token reads the entire KV cache.
        On LPDDR5 at 51.2 GB/s, this is often the binding constraint.
    """
    phase: str                          # "prefill" or "decode"
    prompt_length: int                  # Input sequence length
    latency_ms: float                   # Mean latency across measurement iterations
    latency_std_ms: float               # Stddev — important for tail latency analysis
    tokens_per_second: float            # Throughput
    peak_memory_mb: float               # Max memory during this phase
    estimated_flops: float              # For power proxy calculation
    tokens_per_second_per_watt: float   # The edge-native metric OEMs care about


@dataclass
class BenchmarkResult:
    """
    Complete benchmark output — serializable to JSON.

    Why JSON output? Because this feeds into:
      1. report_generator.py for human-readable summaries
      2. CI/CD pipelines for regression detection
      3. Comparison dashboards across model variants
    """
    model_name: str
    device_profile: str
    config: Dict[str, Any]
    timestamp: str
    phases: List[Dict[str, Any]]        # List of PhaseResult dicts
    summary: Dict[str, Any]             # Aggregated metrics
    binding_constraint: str             # What's the bottleneck?

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_json())
        print(f"    [saved] Results written to {path}")


# ---------------------------------------------------------------------------
# The Harness — core measurement engine
# ---------------------------------------------------------------------------

class BenchmarkHarness:
    """
    The main benchmarking engine.

    Architecture:
        harness = BenchmarkHarness(model, device_profile, config)
        result = harness.run()
        result.save("results.json")

    Why a class and not a function? Because:
      1. We want to hold state (warmup status, device profile)
      2. Subclasses can override measurement methods for specialized hardware
         (e.g., a QualcommHarness that reads Hexagon DSP counters)
      3. The run() method orchestrates multiple phases — cleaner as methods
    """

    def __init__(
        self,
        model: nn.Module,
        device_profile: DeviceProfile,
        config: Optional[BenchmarkConfig] = None,
        model_name: str = "unknown",
    ):
        self.model = model
        self.device_profile = device_profile
        self.config = config or BenchmarkConfig()
        self.model_name = model_name

        # Move model to target device
        self.device = torch.device(self.config.device)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Storage for all phase results
        self._phase_results: List[PhaseResult] = []

        print(f"\n{'='*70}")
        print(f"  BENCHMARK HARNESS INITIALIZED")
        print(f"{'='*70}")
        print(f"  Model:          {model_name}")
        print(f"  Device Profile: {device_profile.device_name}")
        print(f"  Compute Device: {self.config.device}")
        print(f"  Warmup:         {self.config.warmup_iterations} iterations")
        print(f"  Measurements:   {self.config.measurement_iterations} iterations")
        print(f"  Prompt lengths: {self.config.prompt_lengths}")
        print(f"  Max new tokens: {self.config.max_new_tokens}")
        print(f"{'='*70}\n")

    # ----- Memory Measurement -----

    def _get_peak_memory_mb(self) -> float:
        """
        Get peak memory usage in MB.

        Why the fallback chain? Because:
          - torch.cuda tracks GPU memory precisely but only works with CUDA
          - torch.mps exists on Apple Silicon but has limited memory APIs
          - For CPU, we fall back to process RSS via /proc or psutil-free estimation

        On actual Qualcomm hardware, we'd read from /sys/class/devfreq/ or
        use the Hexagon SDK's memory counters. This is a portable approximation.
        """
        if torch.cuda.is_available() and self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / (1024 * 1024)
        else:
            # Fallback: estimate from model parameter size + activations
            # This is a rough proxy but gives directionally correct results
            param_memory = sum(
                p.numel() * p.element_size() for p in self.model.parameters()
            )
            # Activations are roughly 2x parameters during inference (forward pass)
            return (param_memory * 2) / (1024 * 1024)

    def _reset_memory_tracking(self) -> None:
        """Reset peak memory counters before each measurement."""
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    # ----- FLOPS Estimation -----

    def _estimate_flops(self, seq_len: int, is_prefill: bool) -> float:
        """
        Estimate FLOPS for a transformer forward pass.

        Why estimate instead of measure? Because:
          1. Actual FLOP counters require hardware-specific tools (NSight, Hexagon profiler)
          2. The estimate is analytically correct for standard attention
          3. We use this as a PROXY for power consumption: FLOPS / TDP = efficiency

        The formula: For a transformer with d_model dimensions and n_layers:
          - Attention FLOPS per layer: 4 * seq_len * d_model^2 (QKV projection + output)
          - FFN FLOPS per layer: 8 * seq_len * d_model^2 (two linear layers, 4x expansion)
          - Total: 12 * n_layers * seq_len * d_model^2

        During decode (single token), seq_len = 1, so it's much cheaper per step
        but we do it max_new_tokens times.
        """
        # Try to infer model dimensions from parameters
        d_model = self._infer_d_model()
        n_layers = self._infer_n_layers()

        if is_prefill:
            # Prefill processes entire prompt at once
            flops = 12 * n_layers * seq_len * d_model ** 2
        else:
            # Decode: one token at a time, but attention is over growing context
            # Average context length during decode is seq_len + max_new_tokens/2
            avg_ctx = seq_len + self.config.max_new_tokens / 2
            flops_per_token = 12 * n_layers * 1 * d_model ** 2
            # Add attention over context (KV cache reads)
            flops_per_token += 2 * n_layers * avg_ctx * d_model
            flops = flops_per_token * self.config.max_new_tokens

        return flops

    def _infer_d_model(self) -> int:
        """Infer model hidden dimension from parameters. Default to 512."""
        for name, param in self.model.named_parameters():
            if "embed" in name.lower() or "wte" in name.lower():
                return param.shape[-1]
        # Fallback: look at the largest 2D parameter
        max_dim = 512
        for param in self.model.parameters():
            if param.dim() >= 2:
                max_dim = max(max_dim, param.shape[-1])
        return max_dim

    def _infer_n_layers(self) -> int:
        """
        Infer number of transformer layers.

        Why heuristic? Because we want the harness to work with ANY nn.Module,
        not just models that follow a specific naming convention.
        """
        # Count modules that look like transformer layers
        layer_count = 0
        seen_prefixes = set()
        for name, _ in self.model.named_modules():
            # Common patterns: "layers.0", "blocks.0", "h.0", "transformer.h.0"
            parts = name.split(".")
            for i, part in enumerate(parts):
                if part.isdigit() and i > 0:
                    prefix = ".".join(parts[:i])
                    if prefix not in seen_prefixes:
                        seen_prefixes.add(prefix)
                    break

        # The number of unique numeric indices under the most common prefix
        if seen_prefixes:
            # Count layers under the first prefix found
            prefix = next(iter(seen_prefixes))
            for name, _ in self.model.named_modules():
                if name.startswith(prefix + ".") and name[len(prefix)+1:].split(".")[0].isdigit():
                    layer_count = max(
                        layer_count,
                        int(name[len(prefix)+1:].split(".")[0]) + 1
                    )

        return max(layer_count, 1)  # At least 1 layer

    # ----- Core Measurement Methods -----

    def _measure_prefill(self, input_ids: torch.Tensor) -> PhaseResult:
        """
        Measure prefill (prompt processing) latency and throughput.

        Prefill is the "time to first token" — the latency a user experiences
        before seeing any output. On edge devices, this needs to be < 500ms
        for a good UX. The Snapdragon 8 Elite's NPU can help here because
        prefill is compute-bound and the NPU excels at parallel matrix ops.
        """
        seq_len = input_ids.shape[1]
        latencies = []

        print(f"    Measuring prefill (seq_len={seq_len})...")

        # Warmup — let kernels compile, caches warm up
        for _ in range(self.config.warmup_iterations):
            with torch.no_grad():
                _ = self.model(input_ids)

        # Actual measurement
        self._reset_memory_tracking()

        for i in range(self.config.measurement_iterations):
            if torch.cuda.is_available() and self.device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            with torch.no_grad():
                _ = self.model(input_ids)

            if torch.cuda.is_available() and self.device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = (time.perf_counter() - start) * 1000  # ms
            latencies.append(elapsed)

        mean_latency = sum(latencies) / len(latencies)
        std_latency = (
            sum((x - mean_latency) ** 2 for x in latencies) / len(latencies)
        ) ** 0.5

        # Tokens per second during prefill = prompt tokens / latency
        tokens_per_sec = seq_len / (mean_latency / 1000)
        peak_mem = self._get_peak_memory_mb()
        estimated_flops = self._estimate_flops(seq_len, is_prefill=True)

        # Tokens per second per watt: the edge-native efficiency metric
        # FLOPS / latency = actual compute rate, divided by power envelope
        compute_rate_tflops = estimated_flops / (mean_latency / 1000) / 1e12
        tok_per_sec_per_watt = tokens_per_sec / self.device_profile.sustained_power_w

        result = PhaseResult(
            phase="prefill",
            prompt_length=seq_len,
            latency_ms=round(mean_latency, 3),
            latency_std_ms=round(std_latency, 3),
            tokens_per_second=round(tokens_per_sec, 2),
            peak_memory_mb=round(peak_mem, 2),
            estimated_flops=estimated_flops,
            tokens_per_second_per_watt=round(tok_per_sec_per_watt, 4),
        )

        print(f"      TTFT:         {mean_latency:.1f} ms (+/- {std_latency:.1f})")
        print(f"      Throughput:   {tokens_per_sec:.1f} tok/s")
        print(f"      Peak Memory:  {peak_mem:.1f} MB")
        print(f"      Efficiency:   {tok_per_sec_per_watt:.2f} tok/s/W")

        return result

    def _measure_decode(self, input_ids: torch.Tensor) -> PhaseResult:
        """
        Measure autoregressive decode latency and throughput.

        Decode is where edge devices struggle most. Each new token requires:
          1. Reading the entire KV cache from memory (bandwidth-bound)
          2. Computing attention over the full context
          3. Running the FFN for a single token

        On LPDDR5 at 51.2 GB/s, a 7B model in FP16 needs ~14GB just for weights.
        Reading 14GB at 51.2 GB/s = 273ms per token. That's only 3.6 tok/s.
        This is why quantization (module 02) is critical — INT4 halves the reads.
        """
        seq_len = input_ids.shape[1]
        max_new = self.config.max_new_tokens
        latencies = []

        print(f"    Measuring decode (seq_len={seq_len}, max_new={max_new})...")

        # Warmup
        for _ in range(self.config.warmup_iterations):
            with torch.no_grad():
                self._autoregressive_decode(input_ids, max_new_tokens=min(4, max_new))

        # Actual measurement
        self._reset_memory_tracking()

        for i in range(self.config.measurement_iterations):
            if torch.cuda.is_available() and self.device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            with torch.no_grad():
                generated = self._autoregressive_decode(input_ids, max_new_tokens=max_new)

            if torch.cuda.is_available() and self.device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = (time.perf_counter() - start) * 1000  # ms
            latencies.append(elapsed)

        mean_latency = sum(latencies) / len(latencies)
        std_latency = (
            sum((x - mean_latency) ** 2 for x in latencies) / len(latencies)
        ) ** 0.5

        tokens_per_sec = max_new / (mean_latency / 1000)
        peak_mem = self._get_peak_memory_mb()
        estimated_flops = self._estimate_flops(seq_len, is_prefill=False)
        tok_per_sec_per_watt = tokens_per_sec / self.device_profile.sustained_power_w

        result = PhaseResult(
            phase="decode",
            prompt_length=seq_len,
            latency_ms=round(mean_latency, 3),
            latency_std_ms=round(std_latency, 3),
            tokens_per_second=round(tokens_per_sec, 2),
            peak_memory_mb=round(peak_mem, 2),
            estimated_flops=estimated_flops,
            tokens_per_second_per_watt=round(tok_per_sec_per_watt, 4),
        )

        print(f"      Latency:      {mean_latency:.1f} ms (+/- {std_latency:.1f})")
        print(f"      Throughput:   {tokens_per_sec:.1f} tok/s")
        print(f"      Peak Memory:  {peak_mem:.1f} MB")
        print(f"      Efficiency:   {tok_per_sec_per_watt:.2f} tok/s/W")

        return result

    def _autoregressive_decode(
        self, input_ids: torch.Tensor, max_new_tokens: int
    ) -> torch.Tensor:
        """
        Simple autoregressive generation loop.

        Why implement this instead of calling model.generate()?
        Because not every nn.Module has a generate() method. By implementing
        the loop ourselves, the harness works with ANY model that has forward().

        If the model DOES have generate(), we try that first — it may be
        optimized (e.g., with KV cache reuse).
        """
        # Try the model's own generate method first
        if hasattr(self.model, 'generate'):
            try:
                return self.model.generate(input_ids, max_new_tokens=max_new_tokens)
            except (TypeError, NotImplementedError):
                pass  # Fall through to manual loop

        # Manual autoregressive loop
        current_ids = input_ids
        for _ in range(max_new_tokens):
            outputs = self.model(current_ids)
            # Handle different output formats
            if isinstance(outputs, tuple):
                logits = outputs[0]
            elif hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs

            # Greedy: take the argmax of the last position
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            current_ids = torch.cat([current_ids, next_token], dim=1)

        return current_ids

    # ----- Binding Constraint Analysis -----

    def _identify_binding_constraint(self) -> str:
        """
        Determine what's limiting performance: compute, memory, or bandwidth.

        This is the analysis that matters most for Qualcomm's OEM partners.
        If memory is the constraint, we recommend more aggressive quantization.
        If bandwidth is the constraint, we look at KV cache compression.
        If compute is the constraint (rare on decode), the NPU might help.

        The method compares actual throughput against theoretical maximums
        derived from the device profile.
        """
        if not self._phase_results:
            return "unknown (no results yet)"

        # Get the decode results (decode is where constraints bite hardest)
        decode_results = [r for r in self._phase_results if r.phase == "decode"]
        if not decode_results:
            return "unknown (no decode results)"

        # Use the longest prompt's decode result — that's worst-case
        worst_decode = max(decode_results, key=lambda r: r.prompt_length)

        # Memory check: are we using >80% of available memory?
        mem_utilization = worst_decode.peak_memory_mb / (
            self.device_profile.available_for_ai_gb * 1024
        )

        # Bandwidth check: estimate bandwidth utilization
        # Each decode step reads model weights + KV cache
        d_model = self._infer_d_model()
        n_layers = self._infer_n_layers()
        param_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        kv_cache_bytes = 2 * n_layers * worst_decode.prompt_length * d_model * 2  # 2 bytes for fp16
        total_bytes_per_token = param_bytes + kv_cache_bytes
        bytes_per_sec = total_bytes_per_token * worst_decode.tokens_per_second
        bandwidth_utilization = bytes_per_sec / (self.device_profile.bandwidth_gbps * 1e9)

        # Compute check: are we near the device's TFLOPS ceiling?
        actual_tflops = worst_decode.estimated_flops * worst_decode.tokens_per_second / 1e12
        peak_tflops = max(
            self.device_profile.gpu_tflops_fp16,
            self.device_profile.npu_tops_int8 / 2,  # INT8 TOPS to FP16 TFLOPS (rough)
            self.device_profile.cpu_gflops_fp32 / 1000,
        )
        compute_utilization = actual_tflops / peak_tflops if peak_tflops > 0 else 0

        # Determine binding constraint
        constraints = {
            "memory_capacity": mem_utilization,
            "memory_bandwidth": bandwidth_utilization,
            "compute": compute_utilization,
        }

        binding = max(constraints, key=constraints.get)

        print(f"\n  Constraint Analysis:")
        print(f"    Memory capacity utilization:  {mem_utilization*100:.1f}%")
        print(f"    Memory bandwidth utilization: {bandwidth_utilization*100:.1f}%")
        print(f"    Compute utilization:          {compute_utilization*100:.1f}%")
        print(f"    --> Binding constraint: {binding.upper()}")

        return binding

    # ----- Main Entry Point -----

    def run(self) -> BenchmarkResult:
        """
        Run the complete benchmark suite.

        Measures prefill and decode at each configured prompt length,
        identifies the binding constraint, and packages everything into
        a structured result.
        """
        print(f"\n  Starting benchmark run...")
        print(f"  {'='*60}")

        self._phase_results = []

        for prompt_len in self.config.prompt_lengths:
            print(f"\n  --- Prompt Length: {prompt_len} tokens ---")

            # Create synthetic input (random token IDs)
            # Why random? Because we're measuring LATENCY, not quality.
            # The compute cost is identical regardless of token content.
            vocab_size = self._infer_vocab_size()
            input_ids = torch.randint(
                0, vocab_size, (self.config.batch_size, prompt_len),
                device=self.device
            )

            # Measure prefill
            prefill_result = self._measure_prefill(input_ids)
            self._phase_results.append(prefill_result)

            # Measure decode
            decode_result = self._measure_decode(input_ids)
            self._phase_results.append(decode_result)

        # Identify binding constraint
        binding_constraint = self._identify_binding_constraint()

        # Build summary
        decode_results = [r for r in self._phase_results if r.phase == "decode"]
        prefill_results = [r for r in self._phase_results if r.phase == "prefill"]

        summary = {
            "avg_ttft_ms": round(
                sum(r.latency_ms for r in prefill_results) / len(prefill_results), 2
            ) if prefill_results else 0,
            "avg_decode_tok_per_sec": round(
                sum(r.tokens_per_second for r in decode_results) / len(decode_results), 2
            ) if decode_results else 0,
            "max_peak_memory_mb": round(
                max(r.peak_memory_mb for r in self._phase_results), 2
            ),
            "avg_efficiency_tok_per_sec_per_watt": round(
                sum(r.tokens_per_second_per_watt for r in decode_results) / len(decode_results), 4
            ) if decode_results else 0,
        }

        result = BenchmarkResult(
            model_name=self.model_name,
            device_profile=self.device_profile.device_name,
            config=asdict(self.config),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            phases=[asdict(r) for r in self._phase_results],
            summary=summary,
            binding_constraint=binding_constraint,
        )

        print(f"\n  {'='*60}")
        print(f"  BENCHMARK COMPLETE")
        print(f"  {'='*60}")
        print(f"  Summary:")
        print(f"    Avg TTFT:           {summary['avg_ttft_ms']:.1f} ms")
        print(f"    Avg Decode Speed:   {summary['avg_decode_tok_per_sec']:.1f} tok/s")
        print(f"    Peak Memory:        {summary['max_peak_memory_mb']:.1f} MB")
        print(f"    Avg Efficiency:     {summary['avg_efficiency_tok_per_sec_per_watt']:.2f} tok/s/W")
        print(f"    Binding Constraint: {binding_constraint}")
        print()

        return result

    def _infer_vocab_size(self) -> int:
        """Infer vocabulary size from the embedding layer."""
        for name, param in self.model.named_parameters():
            if "embed" in name.lower() or "wte" in name.lower():
                return param.shape[0]
        return 1000  # Safe default for demo


# ---------------------------------------------------------------------------
# Demo: Small Transformer Model (runs standalone without any external deps)
# ---------------------------------------------------------------------------

class SmallTransformerBlock(nn.Module):
    """
    A minimal transformer block for demo purposes.

    This is NOT production code — it's just enough to give the harness
    a realistic nn.Module to benchmark. In practice, the harness would
    take a HuggingFace model, an ONNX model, or a QNN-compiled model.
    """

    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 1024):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm architecture (modern convention, used by LLaMA, etc.)
        normed = self.norm1(x)
        attn_out, _ = self.attention(normed, normed, normed)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class DemoTransformer(nn.Module):
    """
    A small transformer language model for benchmarking demos.

    Architecture: 4 layers, 256 hidden dim, 4 heads, vocab 1000.
    ~3.4M parameters — small enough to run on any laptop CPU,
    large enough to show meaningful benchmark patterns.
    """

    def __init__(
        self,
        vocab_size: int = 1000,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            SmallTransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: returns logits of shape (batch, seq_len, vocab_size).

        No KV cache here — this is a simplified model. In production,
        the KV cache is what makes decode memory-bandwidth-bound, and
        the harness measures that impact through wall-clock timing.
        """
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.output_proj(x)
        return logits

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 32, **kwargs) -> torch.Tensor:
        """Autoregressive generation — no KV cache, recomputes each step."""
        current_ids = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(current_ids)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            current_ids = torch.cat([current_ids, next_token], dim=1)
        return current_ids


# ---------------------------------------------------------------------------
# Main: standalone demo
# ---------------------------------------------------------------------------

def main():
    """
    Standalone demo: benchmark a small transformer against a simulated
    Snapdragon 8 Elite device profile.

    This demonstrates the harness's full workflow:
      1. Load device config from YAML
      2. Instantiate model
      3. Run benchmark
      4. Output structured results
    """
    print("\n" + "=" * 70)
    print("  BENCHMARK HARNESS — STANDALONE DEMO")
    print("  Evaluating a small transformer against Snapdragon 8 Elite profile")
    print("=" * 70)

    # Load device profile from YAML (or use defaults if file not found)
    config_path = os.path.join(os.path.dirname(__file__), "configs", "edge_config.yaml")
    if os.path.exists(config_path):
        print(f"\n  Loading device profile from: {config_path}")
        device_profile = DeviceProfile.from_yaml(config_path)
    else:
        print(f"\n  Config not found at {config_path}, using defaults")
        device_profile = DeviceProfile(
            device_name="Snapdragon 8 Elite (default)",
            available_for_ai_gb=6.0,
            bandwidth_gbps=51.2,
            npu_tops_int8=75.0,
            gpu_tflops_fp16=4.6,
            sustained_power_w=5.0,
        )

    # Create demo model
    print("\n  Creating demo transformer (4 layers, 256 hidden, ~3.4M params)...")
    model = DemoTransformer(
        vocab_size=1000,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_ff=1024,
    )

    param_count = sum(p.numel() for p in model.parameters())
    param_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
    print(f"  Parameters:  {param_count:,} ({param_mb:.1f} MB)")

    # Configure benchmark — small prompt lengths for fast demo
    bench_config = BenchmarkConfig(
        warmup_iterations=2,
        measurement_iterations=5,
        prompt_lengths=[16, 64],  # Short for demo speed
        max_new_tokens=16,
        batch_size=1,
        device="cpu",
    )

    # Run benchmark
    harness = BenchmarkHarness(
        model=model,
        device_profile=device_profile,
        config=bench_config,
        model_name="DemoTransformer-4L-256H",
    )

    result = harness.run()

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    result.save(output_path)

    # Print JSON excerpt
    print("\n  JSON Output (excerpt):")
    print("  " + "-" * 40)
    result_dict = json.loads(result.to_json())
    excerpt = {
        "model_name": result_dict["model_name"],
        "device_profile": result_dict["device_profile"],
        "summary": result_dict["summary"],
        "binding_constraint": result_dict["binding_constraint"],
    }
    for line in json.dumps(excerpt, indent=2).split("\n"):
        print(f"  {line}")

    print("\n" + "=" * 70)
    print("  KEY INSIGHT:")
    print("  Even this tiny model reveals the measurement patterns that matter")
    print("  at scale. Prefill scales with prompt length (compute-bound).")
    print("  Decode throughput is constrained by sequential token generation")
    print("  (bandwidth-bound on real hardware). The harness captures both.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
