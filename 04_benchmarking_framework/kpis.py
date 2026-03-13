#!/usr/bin/env python3
"""
kpis.py — Key Performance Indicators for Edge AI Inference
===========================================================

The JD says "deciding key performance metrics." These are my proposed KPIs,
each motivated by a specific hardware constraint.

Why these specific KPIs?
    When evaluating LLMs on edge devices, cloud-native metrics (TTFT, tokens/sec)
    are necessary but NOT sufficient. Edge adds constraints that cloud doesn't face:

    1. Memory CAPACITY: A phone has 6-8 GB for AI. A 7B FP16 model needs 14 GB.
       So we must measure KV cache memory growth — it can OOM mid-generation.

    2. Memory BANDWIDTH: LPDDR5 at 51.2 GB/s vs HBM3e at 3.35 TB/s. That's 65x.
       Decode throughput is directly bounded by bandwidth. Must measure utilization.

    3. POWER: A phone battery is ~5000 mAh at 3.7V = 18.5 Wh. Sustained AI at 5W
       means 3.7 hours until dead. tokens/second/watt is the metric that determines
       whether a feature ships or gets cut.

    4. THERMAL: Silicon throttles at ~45C skin temp. A benchmark that doesn't measure
       sustained performance under thermal pressure is lying about real-world perf.

    5. HYBRID INFERENCE: The future of edge AI is split — some layers on device,
       some in cloud. We need to measure the combined latency including network RTT.

Each KPI is a dataclass with:
    - name, unit: for reporting
    - measure(): a method to compute the KPI from benchmark data
    - why_it_matters: docstring explaining the hardware motivation

Author: Mihir
"""

import json
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Base KPI — all KPIs inherit from this
# ---------------------------------------------------------------------------

@dataclass
class KPIBase(ABC):
    """
    Abstract base for all KPIs.

    Why an abstract base class? Because:
      1. Enforces a consistent interface: every KPI must implement measure()
      2. Enables the KPIRegistry to treat all KPIs uniformly
      3. Makes it trivial to add new KPIs — just subclass and implement

    The name/unit/value pattern makes serialization to JSON/CSV trivial,
    which matters for the automation pipeline described in the JD.
    """
    name: str = ""
    unit: str = ""
    value: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @abstractmethod
    def measure(self, **kwargs) -> float:
        """Compute the KPI value from provided data."""
        ...

    def to_dict(self) -> Dict[str, Any]:
        """Serialize for JSON output."""
        return {
            "name": self.name,
            "unit": self.unit,
            "value": self.value,
            "metadata": self.metadata,
        }

    def __str__(self) -> str:
        val_str = f"{self.value:.4f}" if self.value is not None else "not measured"
        return f"{self.name}: {val_str} {self.unit}"


# ---------------------------------------------------------------------------
# KPI 1: Tokens Per Second — Decode Throughput
# ---------------------------------------------------------------------------

@dataclass
class TokensPerSecond(KPIBase):
    """
    Decode throughput: how many tokens the model generates per second.

    WHY IT MATTERS:
        This is the most user-visible metric. At < 5 tok/s, text appears
        to "stutter." At > 15 tok/s, it feels like real-time typing.
        At > 30 tok/s, it's faster than most humans can read.

        On edge devices, this is primarily bounded by memory bandwidth.
        A 7B INT4 model needs to read ~3.5 GB of weights per token.
        At 51.2 GB/s (LPDDR5), theoretical max is ~14.6 tok/s.
        In practice, we achieve 60-80% of theoretical due to cache misses,
        memory controller contention, and OS scheduling.

    MEASUREMENT:
        tokens_generated / wall_clock_seconds during decode phase only.
        We exclude prefill because it processes the entire prompt at once
        and has different performance characteristics.
    """
    name: str = "Tokens Per Second"
    unit: str = "tok/s"

    def measure(
        self,
        num_tokens_generated: int = 0,
        decode_time_seconds: float = 0.0,
        **kwargs,
    ) -> float:
        """
        Compute decode throughput.

        Args:
            num_tokens_generated: Number of new tokens produced during decode
            decode_time_seconds: Wall-clock time for the decode phase
        """
        if decode_time_seconds <= 0:
            print("    [WARN] decode_time_seconds <= 0, cannot compute tok/s")
            self.value = 0.0
            return 0.0

        self.value = num_tokens_generated / decode_time_seconds
        self.metadata["num_tokens"] = num_tokens_generated
        self.metadata["decode_time_s"] = round(decode_time_seconds, 4)
        return self.value


# ---------------------------------------------------------------------------
# KPI 2: Time To First Token — Prefill Latency
# ---------------------------------------------------------------------------

@dataclass
class TimeToFirstToken(KPIBase):
    """
    Prefill latency: time from receiving the prompt to producing the first token.

    WHY IT MATTERS:
        TTFT determines perceived responsiveness. Users perceive delays:
          < 200ms: "instant" — the gold standard for on-device AI
          200-500ms: "fast" — acceptable for most applications
          500ms-2s: "noticeable" — users feel a lag
          > 2s: "slow" — unacceptable for conversational AI

        TTFT is compute-bound, not bandwidth-bound, because prefill processes
        the entire prompt in parallel. The NPU's 75 TOPS (INT8) on the
        Snapdragon 8 Elite can help here — but only if the model is quantized
        and the compute graph is compiled for the NPU.

    MEASUREMENT:
        Wall-clock time from input_ids entering the model to the first
        output logit being available. Includes any torch.compile() or
        JIT warmup on the first real invocation.
    """
    name: str = "Time to First Token"
    unit: str = "ms"

    def measure(
        self,
        model: Optional[nn.Module] = None,
        input_ids: Optional[torch.Tensor] = None,
        prefill_time_ms: Optional[float] = None,
        **kwargs,
    ) -> float:
        """
        Measure TTFT either from a provided value or by running the model.

        Two modes:
          1. Provide prefill_time_ms directly (from a pre-run benchmark)
          2. Provide model + input_ids to measure live

        Why both? Because sometimes we have pre-computed results (from the
        harness) and sometimes we want a quick standalone measurement.
        """
        if prefill_time_ms is not None:
            self.value = prefill_time_ms
            self.metadata["source"] = "pre-computed"
            return self.value

        if model is None or input_ids is None:
            print("    [WARN] Need model + input_ids or prefill_time_ms")
            self.value = 0.0
            return 0.0

        model.eval()
        device = next(model.parameters()).device
        input_ids = input_ids.to(device)

        # Synchronize before timing (critical for GPU accuracy)
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        with torch.no_grad():
            _ = model(input_ids)

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_ms = (time.perf_counter() - start) * 1000
        self.value = elapsed_ms
        self.metadata["source"] = "live_measurement"
        self.metadata["prompt_length"] = input_ids.shape[1]
        return self.value


# ---------------------------------------------------------------------------
# KPI 3: Peak Memory — Maximum Memory During Inference
# ---------------------------------------------------------------------------

@dataclass
class PeakMemoryMB(KPIBase):
    """
    Maximum memory consumption during inference, in megabytes.

    WHY IT MATTERS:
        On a phone with 16 GB LPDDR5, the OS + apps consume ~10 GB.
        That leaves ~6 GB for AI workloads. If the model + KV cache +
        activations exceed this, the OS will kill the process.

        Peak memory typically occurs during decode with a long context,
        because the KV cache grows linearly with sequence length:
            KV cache = 2 * n_layers * seq_len * d_model * bytes_per_param

        For LLaMA-7B in FP16 with 4096 context:
            2 * 32 * 4096 * 4096 * 2 = 2 GB just for KV cache
            + 14 GB for weights = 16 GB total (doesn't fit in 6 GB!)

        This is why quantization + KV cache compression are mandatory for edge.

    MEASUREMENT:
        torch.cuda.max_memory_allocated() on GPU.
        Process RSS on CPU (less precise but universally available).
    """
    name: str = "Peak Memory"
    unit: str = "MB"

    def measure(
        self,
        model: Optional[nn.Module] = None,
        input_ids: Optional[torch.Tensor] = None,
        peak_memory_mb: Optional[float] = None,
        **kwargs,
    ) -> float:
        """Measure peak memory from pre-computed value or by estimation."""
        if peak_memory_mb is not None:
            self.value = peak_memory_mb
            self.metadata["source"] = "pre-computed"
            return self.value

        if model is None:
            self.value = 0.0
            return 0.0

        # Estimate from model parameters
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        # During inference, peak memory is roughly:
        #   weights + activations (~1x weights for inference) + KV cache
        # This is a conservative estimate without running the model
        activation_bytes = param_bytes  # Rough approximation for inference

        seq_len = input_ids.shape[1] if input_ids is not None else 512
        # Estimate KV cache: 2 (K+V) * n_layers * seq_len * d_model * elem_size
        d_model = max(p.shape[-1] for p in model.parameters() if p.dim() >= 2)
        n_layers = sum(1 for name, _ in model.named_modules() if "layers." in name and name.count(".") == 1)
        n_layers = max(n_layers, 1)
        kv_cache_bytes = 2 * n_layers * seq_len * d_model * 2  # assuming fp16

        total_bytes = param_bytes + activation_bytes + kv_cache_bytes
        self.value = total_bytes / (1024 * 1024)
        self.metadata["source"] = "estimated"
        self.metadata["param_bytes"] = param_bytes
        self.metadata["kv_cache_bytes"] = kv_cache_bytes
        return self.value


# ---------------------------------------------------------------------------
# KPI 4: Tokens Per Second Per Watt — Edge Efficiency
# ---------------------------------------------------------------------------

@dataclass
class TokensPerSecondPerWatt(KPIBase):
    """
    Efficiency metric: tokens generated per second per watt of power consumed.

    WHY IT MATTERS:
        This is THE edge-native metric. It doesn't exist in cloud benchmarks
        because datacenters have unlimited power. On a phone:

            Battery: 5000 mAh * 3.7V = 18.5 Wh
            AI sustained power: 5W
            Battery life with continuous AI: 3.7 hours

        Every tok/s/W improvement directly extends battery life.
        A model that achieves 3 tok/s/W vs 5 tok/s/W means a user gets
        67% more AI usage per charge.

        Qualcomm's competitive advantage is efficiency per watt. Their NPU
        achieves 75 TOPS at ~5W. An NVIDIA A100 does 312 TOPS at 400W.
        Per-watt: Snapdragon = 15 TOPS/W, A100 = 0.78 TOPS/W.
        But the NPU only helps if the model runs on it (INT8/INT4).

    MEASUREMENT:
        tok/s / sustained_power_watts
        We use sustained power (not burst) because it represents the steady-state
        the user actually experiences during a conversation.
    """
    name: str = "Tokens Per Second Per Watt"
    unit: str = "tok/s/W"

    def measure(
        self,
        tokens_per_second: float = 0.0,
        sustained_power_w: float = 5.0,
        **kwargs,
    ) -> float:
        """
        Compute efficiency from throughput and power envelope.

        Args:
            tokens_per_second: Decode throughput
            sustained_power_w: Device's sustained thermal design power
        """
        if sustained_power_w <= 0:
            print("    [WARN] sustained_power_w <= 0, cannot compute efficiency")
            self.value = 0.0
            return 0.0

        self.value = tokens_per_second / sustained_power_w
        self.metadata["tokens_per_second"] = round(tokens_per_second, 2)
        self.metadata["power_w"] = sustained_power_w

        # Compute battery life estimate assuming 18.5 Wh battery
        battery_wh = 18.5
        continuous_hours = battery_wh / sustained_power_w
        self.metadata["continuous_ai_hours"] = round(continuous_hours, 1)

        return self.value


# ---------------------------------------------------------------------------
# KPI 5: KV Cache Memory — At a Given Context Length
# ---------------------------------------------------------------------------

@dataclass
class KVCacheMemoryMB(KPIBase):
    """
    Memory consumed by the Key-Value cache at a given context length.

    WHY IT MATTERS:
        The KV cache is the silent memory killer on edge devices. It grows
        LINEARLY with context length and LINEARLY with number of layers:

            KV_cache_bytes = 2 * n_layers * context_len * d_head * n_heads * bytes_per_param

        For a 7B model (32 layers, 32 heads, 128 d_head) in FP16 at 4K context:
            2 * 32 * 4096 * 128 * 32 * 2 = 2,147,483,648 bytes = 2 GB

        At 8K context: 4 GB. At 32K context: 16 GB — more than the device has!

        This is why KV cache compression (GQA, MQA, sliding window) is critical.
        LLaMA 3 uses GQA with 8 KV heads instead of 32, reducing KV cache by 4x.

        We measure this to determine the maximum context length a device can support.

    MEASUREMENT:
        Analytical computation from model architecture parameters,
        validated against actual memory delta during generation.
    """
    name: str = "KV Cache Memory"
    unit: str = "MB"

    def measure(
        self,
        n_layers: int = 32,
        n_kv_heads: int = 32,
        d_head: int = 128,
        context_length: int = 4096,
        bytes_per_param: int = 2,  # FP16 = 2, INT8 = 1, INT4 = 0.5
        **kwargs,
    ) -> float:
        """
        Compute KV cache memory for a given architecture and context length.

        Why analytical instead of empirical? Because:
          1. It's exact — no measurement noise
          2. We can predict memory at context lengths we haven't tested
          3. It runs without the actual model (useful for capacity planning)
        """
        # K and V each have: n_layers * context_length * n_kv_heads * d_head * bytes_per_param
        # Factor of 2 for K + V
        kv_bytes = 2 * n_layers * context_length * n_kv_heads * d_head * bytes_per_param
        self.value = kv_bytes / (1024 * 1024)

        self.metadata["n_layers"] = n_layers
        self.metadata["n_kv_heads"] = n_kv_heads
        self.metadata["d_head"] = d_head
        self.metadata["context_length"] = context_length
        self.metadata["bytes_per_param"] = bytes_per_param
        self.metadata["precision"] = {2: "FP16", 1: "INT8", 0.5: "INT4"}.get(
            bytes_per_param, f"{bytes_per_param}B"
        )

        # Compute max context length that fits in a given memory budget
        budget_mb = kwargs.get("memory_budget_mb", 2048)
        max_ctx = int((budget_mb * 1024 * 1024) / (2 * n_layers * n_kv_heads * d_head * bytes_per_param))
        self.metadata["max_context_for_budget_mb"] = budget_mb
        self.metadata["max_context_length"] = max_ctx

        return self.value


# ---------------------------------------------------------------------------
# KPI 6: Quality Score — Accuracy at Given Quantization
# ---------------------------------------------------------------------------

@dataclass
class QualityScore(KPIBase):
    """
    Model quality (accuracy/perplexity) at a given quantization level.

    WHY IT MATTERS:
        Quantization is a TRADE-OFF: lower precision = less memory + faster
        inference, but potentially worse outputs. The question isn't "should we
        quantize?" (we must, on edge). The question is "how much quality do we
        sacrifice for how much speedup?"

        Empirically, well-calibrated INT4 quantization (e.g., GPTQ, AWQ) on
        LLaMA-7B loses < 1% on most benchmarks. But poorly calibrated INT4
        can lose 5-10%, which is unacceptable.

        This KPI tracks quality across quantization levels so we can find
        the Pareto frontier: maximum throughput at acceptable quality.

    MEASUREMENT:
        Perplexity on a reference dataset (e.g., WikiText-2), or accuracy on
        a task-specific benchmark. Lower perplexity = better.

        For this demo, we simulate with synthetic data.
    """
    name: str = "Quality Score"
    unit: str = "perplexity"

    def measure(
        self,
        model: Optional[nn.Module] = None,
        eval_data: Optional[torch.Tensor] = None,
        perplexity: Optional[float] = None,
        quantization_bits: int = 16,
        **kwargs,
    ) -> float:
        """
        Measure or accept a quality score.

        If perplexity is provided directly, use it.
        Otherwise, compute cross-entropy loss on eval_data.
        """
        if perplexity is not None:
            self.value = perplexity
            self.metadata["source"] = "provided"
            self.metadata["quantization_bits"] = quantization_bits
            return self.value

        if model is not None and eval_data is not None:
            model.eval()
            device = next(model.parameters()).device
            eval_data = eval_data.to(device)

            with torch.no_grad():
                outputs = model(eval_data)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                elif hasattr(outputs, 'logits'):
                    logits = outputs.logits
                else:
                    logits = outputs

                # Shift for next-token prediction
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = eval_data[:, 1:].contiguous()

                loss_fn = nn.CrossEntropyLoss()
                loss = loss_fn(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
                self.value = math.exp(loss.item())
        else:
            # Synthetic: simulate quantization quality degradation
            # Empirical observation: each halving of bits adds ~0.1-0.5 perplexity
            base_perplexity = 8.5  # Typical for a 7B model on WikiText-2
            degradation = {16: 0.0, 8: 0.1, 4: 0.3, 3: 0.8, 2: 3.5}
            self.value = base_perplexity + degradation.get(quantization_bits, 1.0)

        self.metadata["quantization_bits"] = quantization_bits
        return self.value


# ---------------------------------------------------------------------------
# KPI 7: Bandwidth Utilization — % of Theoretical Memory Bandwidth Used
# ---------------------------------------------------------------------------

@dataclass
class BandwidthUtilization(KPIBase):
    """
    Percentage of theoretical memory bandwidth actually utilized during decode.

    WHY IT MATTERS:
        Decode throughput is fundamentally bounded by memory bandwidth:
            max_tok/s = bandwidth / model_bytes_per_token

        If bandwidth utilization is low (< 50%), it means:
          - The memory controller is underutilized (scheduling issue)
          - Cache misses are causing stalls
          - The compute pipeline has bubbles

        High utilization (> 80%) means we're near the hardware limit.
        The only way to go faster is:
          1. Reduce model_bytes_per_token (more aggressive quantization)
          2. Increase bandwidth (next-gen memory, e.g., LPDDR5X at 68 GB/s)

        Qualcomm's memory controller is highly optimized for sequential reads
        (which is what model weight loading is). Knowing utilization tells us
        whether the software stack is extracting the hardware's potential.

    MEASUREMENT:
        (model_bytes_read_per_token * tokens_per_second) / theoretical_bandwidth
    """
    name: str = "Bandwidth Utilization"
    unit: str = "%"

    def measure(
        self,
        model_size_bytes: int = 0,
        tokens_per_second: float = 0.0,
        theoretical_bandwidth_gbps: float = 51.2,
        **kwargs,
    ) -> float:
        """
        Compute memory bandwidth utilization during decode.

        Args:
            model_size_bytes: Total model weight bytes (read every token in decode)
            tokens_per_second: Measured decode throughput
            theoretical_bandwidth_gbps: Device's peak memory bandwidth
        """
        if theoretical_bandwidth_gbps <= 0 or model_size_bytes <= 0:
            self.value = 0.0
            return 0.0

        # Bytes read per second = model_size * tokens_per_second
        # (Every decode step reads all weights from memory)
        actual_bytes_per_sec = model_size_bytes * tokens_per_second
        theoretical_bytes_per_sec = theoretical_bandwidth_gbps * 1e9

        self.value = (actual_bytes_per_sec / theoretical_bytes_per_sec) * 100

        self.metadata["model_size_gb"] = round(model_size_bytes / 1e9, 2)
        self.metadata["actual_bandwidth_gbps"] = round(actual_bytes_per_sec / 1e9, 2)
        self.metadata["theoretical_bandwidth_gbps"] = theoretical_bandwidth_gbps

        # Compute maximum possible tok/s given this bandwidth
        max_tok_per_sec = theoretical_bytes_per_sec / model_size_bytes
        self.metadata["theoretical_max_tok_per_sec"] = round(max_tok_per_sec, 1)

        return self.value


# ---------------------------------------------------------------------------
# KPI 8: Hybrid Latency — Edge-Cloud Split Inference
# ---------------------------------------------------------------------------

@dataclass
class HybridLatency(KPIBase):
    """
    Total latency for hybrid edge-cloud inference:
    local_inference + network_rtt + cloud_inference.

    WHY IT MATTERS:
        The future of edge AI isn't "everything on device" or "everything in cloud."
        It's HYBRID: run early layers locally, send intermediate representations
        to the cloud for heavy computation, receive the result.

        Use cases:
          - Small model on device generates a draft, cloud model verifies/refines
          - First N layers on device (close to user data), rest in cloud
          - On-device for privacy-sensitive content, cloud for complex reasoning

        The total latency must account for:
          1. Local inference time (on-device portion)
          2. Network RTT (4G: ~50ms, 5G: ~10ms, WiFi: ~5ms)
          3. Cloud inference time (faster per-token but has network overhead)
          4. Data transfer size (compressed intermediate tensors)

        If network_rtt > local_inference_savings, hybrid is WORSE than all-local.
        This KPI helps find the optimal split point.

    MEASUREMENT:
        Simulated by adding measured local time + estimated/measured network RTT
        + estimated cloud inference time.
    """
    name: str = "Hybrid Latency"
    unit: str = "ms"

    def measure(
        self,
        local_inference_ms: float = 0.0,
        network_rtt_ms: float = 10.0,       # 5G default
        cloud_inference_ms: float = 0.0,
        data_transfer_mb: float = 0.0,
        network_bandwidth_mbps: float = 100.0,  # Typical 5G
        **kwargs,
    ) -> float:
        """
        Compute total hybrid inference latency.

        Args:
            local_inference_ms: Time for on-device computation
            network_rtt_ms: Round-trip network latency
            cloud_inference_ms: Time for cloud-side computation
            data_transfer_mb: Size of data sent to/from cloud
            network_bandwidth_mbps: Network throughput
        """
        # Data transfer time: upload intermediate + download result
        transfer_time_ms = 0.0
        if data_transfer_mb > 0 and network_bandwidth_mbps > 0:
            transfer_time_ms = (data_transfer_mb / network_bandwidth_mbps) * 8 * 1000
            # Factor of 8: MB to Mb (megabytes to megabits)

        total_ms = local_inference_ms + network_rtt_ms + transfer_time_ms + cloud_inference_ms
        self.value = total_ms

        self.metadata["local_inference_ms"] = round(local_inference_ms, 2)
        self.metadata["network_rtt_ms"] = round(network_rtt_ms, 2)
        self.metadata["transfer_time_ms"] = round(transfer_time_ms, 2)
        self.metadata["cloud_inference_ms"] = round(cloud_inference_ms, 2)

        # Compare to all-local and all-cloud baselines
        # (These help determine if hybrid is actually beneficial)
        all_local_ms = kwargs.get("all_local_ms", None)
        all_cloud_ms = kwargs.get("all_cloud_ms", None)

        if all_local_ms is not None:
            self.metadata["all_local_ms"] = round(all_local_ms, 2)
            self.metadata["hybrid_vs_local_speedup"] = round(all_local_ms / total_ms, 2) if total_ms > 0 else 0

        if all_cloud_ms is not None:
            self.metadata["all_cloud_ms"] = round(all_cloud_ms, 2)
            self.metadata["hybrid_vs_cloud_speedup"] = round(all_cloud_ms / total_ms, 2) if total_ms > 0 else 0

        return self.value


# ---------------------------------------------------------------------------
# KPI Registry — Collects and reports all KPIs
# ---------------------------------------------------------------------------

class KPIRegistry:
    """
    Registry that collects, manages, and reports all KPIs.

    Why a registry? Because:
      1. New KPIs can be registered without modifying existing code
      2. The report generator can iterate over all KPIs uniformly
      3. We can enable/disable KPIs per device profile (e.g., skip
         BandwidthUtilization for a device we don't know the bandwidth of)

    Usage:
        registry = KPIRegistry()
        registry.register(TokensPerSecond())
        registry.register(TimeToFirstToken())
        registry.measure_all(tokens_generated=64, decode_time_seconds=1.5, ...)
        registry.report()
    """

    def __init__(self):
        self._kpis: Dict[str, KPIBase] = {}
        self._measurement_order: List[str] = []  # Track insertion order

    def register(self, kpi: KPIBase) -> None:
        """
        Register a KPI for tracking.

        Why not auto-discover? Because different device profiles need
        different KPI sets. An edge benchmark needs tokens/second/watt;
        a datacenter benchmark doesn't. Explicit registration > magic.
        """
        self._kpis[kpi.name] = kpi
        if kpi.name not in self._measurement_order:
            self._measurement_order.append(kpi.name)

    def register_standard_edge_kpis(self) -> None:
        """
        Register the standard KPI set for edge device evaluation.

        This is the opinionated default: these are the KPIs I believe
        are most important for evaluating LLMs on Snapdragon-class hardware.
        """
        self.register(TokensPerSecond())
        self.register(TimeToFirstToken())
        self.register(PeakMemoryMB())
        self.register(TokensPerSecondPerWatt())
        self.register(KVCacheMemoryMB())
        self.register(QualityScore())
        self.register(BandwidthUtilization())
        self.register(HybridLatency())
        print("  [registry] Registered 8 standard edge KPIs")

    def get(self, name: str) -> Optional[KPIBase]:
        """Get a KPI by name."""
        return self._kpis.get(name)

    def measure_all(self, **kwargs) -> Dict[str, float]:
        """
        Measure all registered KPIs with provided data.

        Each KPI's measure() method takes keyword arguments. We pass ALL
        kwargs to ALL KPIs — each one extracts what it needs. This is
        intentional: it's easier to pass a superset than to figure out
        which KPI needs which argument.
        """
        results = {}
        for name in self._measurement_order:
            kpi = self._kpis[name]
            try:
                value = kpi.measure(**kwargs)
                results[name] = value
            except Exception as e:
                print(f"    [WARN] Failed to measure {name}: {e}")
                results[name] = None
        return results

    def report(self) -> None:
        """Print a formatted report of all KPI values."""
        print(f"\n  {'='*60}")
        print(f"  KPI REPORT")
        print(f"  {'='*60}")
        print(f"  {'KPI':<35} {'Value':>12} {'Unit':<15}")
        print(f"  {'-'*62}")

        for name in self._measurement_order:
            kpi = self._kpis[name]
            val_str = f"{kpi.value:.4f}" if kpi.value is not None else "N/A"
            print(f"  {kpi.name:<35} {val_str:>12} {kpi.unit:<15}")

        print(f"  {'='*60}\n")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize all KPIs for JSON output."""
        return {
            name: self._kpis[name].to_dict()
            for name in self._measurement_order
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def identify_binding_constraints(
        self,
        memory_budget_mb: float = 6144,  # 6 GB default
        ttft_target_ms: float = 500,
        throughput_target_tok_s: float = 10,
    ) -> List[str]:
        """
        Identify which constraints are binding (limiting deployment).

        This is the analytical payoff of having structured KPIs.
        Instead of a human eyeballing numbers, we programmatically
        determine what needs fixing.
        """
        constraints = []

        peak_mem = self.get("Peak Memory")
        if peak_mem and peak_mem.value and peak_mem.value > memory_budget_mb:
            constraints.append(
                f"MEMORY: {peak_mem.value:.0f} MB exceeds {memory_budget_mb:.0f} MB budget"
            )

        ttft = self.get("Time to First Token")
        if ttft and ttft.value and ttft.value > ttft_target_ms:
            constraints.append(
                f"TTFT: {ttft.value:.0f} ms exceeds {ttft_target_ms:.0f} ms target"
            )

        throughput = self.get("Tokens Per Second")
        if throughput and throughput.value and throughput.value < throughput_target_tok_s:
            constraints.append(
                f"THROUGHPUT: {throughput.value:.1f} tok/s below {throughput_target_tok_s:.0f} tok/s target"
            )

        bw_util = self.get("Bandwidth Utilization")
        if bw_util and bw_util.value and bw_util.value > 90:
            constraints.append(
                f"BANDWIDTH: {bw_util.value:.1f}% utilization — near hardware limit"
            )

        return constraints


# ---------------------------------------------------------------------------
# Main: standalone demo
# ---------------------------------------------------------------------------

def main():
    """
    Demonstrate all KPIs with synthetic data.

    This shows how the KPI system works end-to-end:
      1. Register KPIs
      2. Measure with provided data
      3. Generate a report
      4. Identify binding constraints
    """
    print("\n" + "=" * 70)
    print("  KPI FRAMEWORK — STANDALONE DEMO")
    print("  Demonstrating all 8 edge AI inference KPIs")
    print("=" * 70)

    # --- Create the registry and register all KPIs ---
    print("\n  Step 1: Registering KPIs...")
    registry = KPIRegistry()
    registry.register_standard_edge_kpis()

    # --- Measure all KPIs with synthetic data ---
    # These values simulate a 7B model in INT4 on Snapdragon 8 Elite
    print("\n  Step 2: Measuring KPIs (simulated 7B INT4 model)...")
    print("  " + "-" * 50)

    results = registry.measure_all(
        # TokensPerSecond
        num_tokens_generated=64,
        decode_time_seconds=5.2,            # 12.3 tok/s — realistic for INT4 on SD8E

        # TimeToFirstToken
        prefill_time_ms=280.0,              # 280ms for 512-token prompt

        # PeakMemoryMB
        peak_memory_mb=4200.0,              # 3.5GB weights + 700MB KV cache

        # TokensPerSecondPerWatt
        tokens_per_second=12.3,
        sustained_power_w=5.0,

        # KVCacheMemoryMB
        n_layers=32,
        n_kv_heads=8,                       # GQA with 8 KV heads (LLaMA 3 style)
        d_head=128,
        context_length=4096,
        bytes_per_param=1,                  # INT8 KV cache
        memory_budget_mb=2048,

        # QualityScore
        perplexity=8.8,                     # Slight degradation from FP16's 8.5
        quantization_bits=4,

        # BandwidthUtilization
        model_size_bytes=3_500_000_000,     # 3.5 GB in INT4
        theoretical_bandwidth_gbps=51.2,

        # HybridLatency
        local_inference_ms=150.0,           # First 8 layers on device
        network_rtt_ms=10.0,                # 5G
        cloud_inference_ms=50.0,            # Remaining 24 layers on cloud
        data_transfer_mb=2.0,               # Compressed intermediate tensor
        network_bandwidth_mbps=100.0,       # 5G throughput
        all_local_ms=420.0,                 # Baseline: all on device
        all_cloud_ms=80.0,                  # Baseline: all in cloud (no privacy)
    )

    # --- Report ---
    print("\n  Step 3: KPI Report")
    registry.report()

    # --- Binding constraints ---
    print("  Step 4: Binding Constraint Analysis")
    print("  " + "-" * 50)
    constraints = registry.identify_binding_constraints(
        memory_budget_mb=6144,    # 6 GB available
        ttft_target_ms=500,       # 500ms target
        throughput_target_tok_s=15,  # 15 tok/s target (aggressive)
    )

    if constraints:
        print("  Binding constraints found:")
        for c in constraints:
            print(f"    - {c}")
    else:
        print("  All constraints satisfied! Model is deployment-ready.")

    # --- Individual KPI deep-dive ---
    print(f"\n  Step 5: Individual KPI Details")
    print("  " + "-" * 50)

    # Show KV cache analysis
    kv = registry.get("KV Cache Memory")
    if kv:
        print(f"\n  KV Cache Analysis:")
        print(f"    Memory at 4K context: {kv.value:.1f} MB")
        print(f"    Max context for 2GB budget: {kv.metadata.get('max_context_length', 'N/A')} tokens")
        print(f"    Precision: {kv.metadata.get('precision', 'N/A')}")

    # Show bandwidth analysis
    bw = registry.get("Bandwidth Utilization")
    if bw:
        print(f"\n  Bandwidth Analysis:")
        print(f"    Utilization: {bw.value:.1f}%")
        print(f"    Actual bandwidth: {bw.metadata.get('actual_bandwidth_gbps', 0):.1f} GB/s")
        print(f"    Theoretical max tok/s: {bw.metadata.get('theoretical_max_tok_per_sec', 0):.1f}")

    # Show hybrid analysis
    hybrid = registry.get("Hybrid Latency")
    if hybrid:
        print(f"\n  Hybrid Inference Analysis:")
        print(f"    Total hybrid latency: {hybrid.value:.1f} ms")
        print(f"      Local:    {hybrid.metadata.get('local_inference_ms', 0):.1f} ms")
        print(f"      Network:  {hybrid.metadata.get('network_rtt_ms', 0):.1f} ms")
        print(f"      Transfer: {hybrid.metadata.get('transfer_time_ms', 0):.1f} ms")
        print(f"      Cloud:    {hybrid.metadata.get('cloud_inference_ms', 0):.1f} ms")
        speedup = hybrid.metadata.get('hybrid_vs_local_speedup', 0)
        print(f"    Speedup vs all-local: {speedup:.2f}x")

    # --- JSON output ---
    print(f"\n  Step 6: JSON Output (excerpt)")
    print("  " + "-" * 50)
    all_kpis = registry.to_dict()
    for name, data in list(all_kpis.items())[:3]:
        print(f"\n  {name}:")
        print(f"    value: {data['value']}")
        print(f"    unit:  {data['unit']}")
    print(f"  ... ({len(all_kpis) - 3} more KPIs)")

    print("\n" + "=" * 70)
    print("  KEY INSIGHT:")
    print("  These 8 KPIs form a complete picture of edge AI feasibility.")
    print("  Cloud metrics (tok/s, TTFT) are necessary but not sufficient.")
    print("  Edge-specific metrics (tok/s/W, bandwidth utilization, KV cache)")
    print("  determine whether a model SHIPS or gets cut from the product.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
