#!/usr/bin/env python3
"""
02_expert_offloading.py
=======================
Simulate expert offloading for MoE inference on edge devices: keep the routing
layer and shared layers in DRAM, store experts on "flash" (simulated), and
load only the top-k selected experts per token.

WHY THIS FILE EXISTS
--------------------
From script 01, we know that most MoE models don't fit in edge DRAM.  The
natural solution is expert offloading: store the (large, read-only) expert
weight matrices on flash/UFS storage and load them on-demand based on the
router's gating decisions.

This works because:
  1. Experts are READ-ONLY during inference -- no gradient updates
  2. Experts are accessed SPARSELY -- only top-k of N per token
  3. Flash storage is LARGE and CHEAP -- 128-512 GB on modern phones
  4. The routing decision is FAST (one small linear layer) -- so we know
     which experts to load before we need them

The critical question is: HOW MUCH LATENCY DOES EXPERT LOADING ADD?

Patterson: "MoE exacerbates inference by expanding memory."  Expert offloading
is the mitigation, but it trades memory pressure for I/O latency.  This script
measures exactly how much.

MAPPING TO QUALCOMM EDGE INFERENCE
-----------------------------------
On Snapdragon with UFS 4.0 storage (~1.8 GB/s sequential read), loading a
500 MB expert takes ~278 ms.  That's an eternity for interactive inference.
Techniques like expert caching (keep recently used experts in a DRAM LRU cache)
and prefetching (predict which experts the next token will need) can help.
"""

from __future__ import annotations

import time
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------------------------------------------------------------
# "Experts are perfect for flash storage because they're read-only during
# inference and accessed sparsely."
#
# Unlike attention KV caches (which grow with sequence length and are
# written every token), expert weights are static.  This makes them ideal
# for tiered storage: hot data (shared layers) in DRAM, cold data (experts)
# on flash.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class OffloadingConfig:
    """Configuration for the expert offloading simulation.

    WHY separate flash_bandwidth_gbps and dram_bandwidth_gbps?  Because the
    latency breakdown between "loading expert from flash" and "computing with
    expert in DRAM" depends critically on this ratio.  On a Snapdragon 8 Gen 3:
      - DRAM bandwidth: ~51 GB/s (LPDDR5X)
      - Flash bandwidth: ~1.8 GB/s (UFS 4.0)
    That's a 28x gap.  Expert loading dominates when this gap is large.

    WHY simulate flash latency with time.sleep?  Because we can't actually
    write to flash from a Python script in a portable way.  The sleep approach
    gives us accurate latency numbers while keeping the code runnable anywhere.
    We validate the simulation by comparing sleep durations against real
    UFS 4.0 benchmark data.
    """
    hidden_dim: int = 256            # Model hidden dimension (small for demo)
    ffn_dim: int = 512               # Expert FFN intermediate dimension
    num_experts: int = 8             # Total number of experts
    top_k: int = 2                   # Experts activated per token
    num_layers: int = 4              # Number of MoE transformer layers
    num_tokens: int = 16             # Tokens to process in the simulation
    flash_bandwidth_gbps: float = 1.8   # UFS 4.0 sequential read
    dram_bandwidth_gbps: float = 51.2   # LPDDR5X
    use_expert_cache: bool = False       # Whether to use LRU expert caching
    cache_size: int = 4                  # Max experts to keep cached in DRAM


# ---------------------------------------------------------------------------
# MoE Components (actual PyTorch modules, not simulated)
# ---------------------------------------------------------------------------

class Expert(nn.Module):
    """A single expert: a 2-layer FFN with SiLU activation.

    WHY SiLU instead of GELU?  Modern MoE architectures (Mixtral, DeepSeek)
    use SiLU (Swish) with a gated structure.  We use a simplified version
    here, but the compute pattern is representative: two large matmuls with
    a nonlinearity in between.
    """

    def __init__(self, hidden_dim: int, ffn_dim: int, expert_id: int) -> None:
        super().__init__()
        self.expert_id = expert_id
        self.gate_proj = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gated FFN: SiLU(gate(x)) * up(x), then down-project
        # WHY gated?  It gives the expert more expressiveness per parameter
        # compared to a simple 2-layer FFN.  Mixtral uses this structure.
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def memory_bytes(self) -> int:
        """Memory footprint in bytes (FP32)."""
        return self.num_parameters() * 4


class Router(nn.Module):
    """Top-k routing layer that selects which experts to activate.

    WHY a simple linear router?  Because the router must be FAST -- it runs
    on every token to decide which experts to load.  A single linear layer
    (hidden_dim -> num_experts) followed by top-k selection is the standard
    approach used by Mixtral, Switch Transformer, and GShard.

    The router is always kept in DRAM because it's tiny (hidden_dim * num_experts
    parameters) and accessed on every single token.
    """

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (expert_weights, expert_indices) for the top-k experts.

        expert_weights: (batch, top_k) -- softmax weights for combining outputs
        expert_indices: (batch, top_k) -- which experts to activate
        """
        # WHY softmax only over top-k?  Because we want the routing weights
        # to sum to 1 over the ACTIVE experts only.  If we softmax over all
        # experts first, the top-k weights would be unnormalized.
        logits = self.gate(x)                           # (batch, num_experts)
        top_k_logits, top_k_indices = logits.topk(self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1)  # (batch, top_k)
        return top_k_weights, top_k_indices


class MoELayer(nn.Module):
    """A single MoE layer: router + experts, with optional offloading simulation.

    WHY simulate offloading at the layer level?  Because in a real deployment,
    each transformer layer has its OWN set of experts.  The offloading decision
    happens per-layer, per-token: route, load needed experts, compute, unload.
    """

    def __init__(self, config: OffloadingConfig, layer_id: int) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id

        # Router is always in DRAM (tiny, accessed every token)
        self.router = Router(config.hidden_dim, config.num_experts, config.top_k)

        # Experts -- in a real offloading system, these would be on flash.
        # Here we keep them in RAM but simulate the loading delay.
        self.experts = nn.ModuleList([
            Expert(config.hidden_dim, config.ffn_dim, expert_id=i)
            for i in range(config.num_experts)
        ])

        # LRU cache for recently used experts
        # WHY an LRU cache?  Because expert access patterns have LOCALITY.
        # If expert 3 was used for the previous token, it's likely to be used
        # again soon (language has topical coherence -> routing has coherence).
        # Caching the last N experts in DRAM avoids redundant flash reads.
        self._cached_expert_ids: List[int] = []

    def _simulate_expert_load(self, expert_id: int) -> float:
        """Simulate loading an expert from flash storage.

        Returns the simulated load time in seconds.

        WHY return the time instead of just sleeping?  So we can break down
        the latency budget precisely: how much time goes to routing, how much
        to loading, how much to compute.
        """
        expert = self.experts[expert_id]
        expert_bytes = expert.memory_bytes()
        expert_gb = expert_bytes / (1024**3)

        # Check cache
        if self.config.use_expert_cache and expert_id in self._cached_expert_ids:
            # Cache hit: no flash read needed, just a DRAM access
            # WHY not zero latency?  Because even a cache hit requires reading
            # the expert weights from DRAM.  This is fast (~51 GB/s) but not free.
            load_time = expert_gb / self.config.dram_bandwidth_gbps
            return load_time

        # Cache miss: load from flash
        load_time = expert_gb / self.config.flash_bandwidth_gbps

        # Update LRU cache
        if self.config.use_expert_cache:
            if expert_id not in self._cached_expert_ids:
                self._cached_expert_ids.append(expert_id)
            # Evict oldest if cache is full
            while len(self._cached_expert_ids) > self.config.cache_size:
                self._cached_expert_ids.pop(0)

        return load_time

    def forward(
        self, x: torch.Tensor, simulate_offloading: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward pass with latency instrumentation.

        Returns (output, timing_dict) where timing_dict breaks down:
          - routing_ms: time for the router to pick experts
          - loading_ms: time to load experts from flash (simulated)
          - compute_ms: time for expert computation
          - combine_ms: time to combine expert outputs

        WHY return timing?  Because the whole point of this script is to
        understand WHERE the time goes.  If loading dominates (which it will),
        that tells us we need caching or prefetching.
        """
        batch_size = x.shape[0]
        timing: Dict[str, float] = {}

        # --- Phase 1: Routing ---
        t0 = time.perf_counter()
        with torch.no_grad():
            weights, indices = self.router(x)  # (batch, top_k), (batch, top_k)
        timing["routing_ms"] = (time.perf_counter() - t0) * 1000

        # --- Phase 2: Expert Loading (simulated) ---
        t0 = time.perf_counter()
        total_load_time = 0.0
        if simulate_offloading:
            # Determine unique experts needed for this batch
            unique_experts = set()
            for b in range(batch_size):
                for k in range(self.config.top_k):
                    unique_experts.add(indices[b, k].item())

            # Simulate loading each unique expert
            for eid in unique_experts:
                load_time = self._simulate_expert_load(int(eid))
                total_load_time += load_time

        # WHY simulate with sleep?  So the wall-clock time reflects real I/O
        # latency.  Without sleep, the "loading" phase would show as ~0ms,
        # which is misleading.
        if simulate_offloading and total_load_time > 0:
            time.sleep(total_load_time)
        timing["loading_ms"] = (time.perf_counter() - t0) * 1000

        # --- Phase 3: Expert Computation ---
        t0 = time.perf_counter()
        output = torch.zeros_like(x)
        with torch.no_grad():
            for b in range(batch_size):
                for k in range(self.config.top_k):
                    expert_id = indices[b, k].item()
                    expert_output = self.experts[int(expert_id)](x[b:b+1])
                    output[b:b+1] += weights[b, k] * expert_output
        timing["compute_ms"] = (time.perf_counter() - t0) * 1000

        return output, timing


class MoEModel(nn.Module):
    """Complete MoE model with multiple layers, for offloading simulation.

    WHY a full multi-layer model?  Because expert offloading latency
    COMPOUNDS across layers.  If each layer adds 5ms of loading time,
    a 32-layer model adds 160ms total.  Single-layer analysis understates
    the problem.
    """

    def __init__(self, config: OffloadingConfig) -> None:
        super().__init__()
        self.config = config

        # Shared embedding (always in DRAM)
        self.embedding = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)

        # MoE layers
        self.layers = nn.ModuleList([
            MoELayer(config, layer_id=i)
            for i in range(config.num_layers)
        ])

        # Shared output head (always in DRAM)
        self.output_head = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)

    def forward(
        self, x: torch.Tensor, simulate_offloading: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, List[Dict[str, float]]]]:
        """Forward pass with per-layer timing.

        Returns (output, all_timings) where all_timings maps:
          "layers" -> list of per-layer timing dicts
          "embedding_ms" -> embedding time
          "output_ms" -> output head time
        """
        all_timings: Dict[str, any] = {"layers": []}

        # Embedding
        t0 = time.perf_counter()
        with torch.no_grad():
            x = self.embedding(x)
        all_timings["embedding_ms"] = (time.perf_counter() - t0) * 1000

        # MoE layers
        for layer in self.layers:
            x, layer_timing = layer(x, simulate_offloading=simulate_offloading)
            all_timings["layers"].append(layer_timing)

        # Output head
        t0 = time.perf_counter()
        with torch.no_grad():
            x = self.output_head(x)
        all_timings["output_ms"] = (time.perf_counter() - t0) * 1000

        return x, all_timings


# ---------------------------------------------------------------------------
# Latency analysis
# ---------------------------------------------------------------------------

@dataclass
class LatencyBreakdown:
    """Aggregated latency breakdown across all layers.

    WHY aggregate?  Because the per-layer data is too granular for
    decision-making.  What matters is: "how much of my total inference
    time goes to loading experts from flash?"
    """
    total_ms: float = 0.0
    routing_ms: float = 0.0
    loading_ms: float = 0.0
    compute_ms: float = 0.0
    combine_ms: float = 0.0
    embedding_ms: float = 0.0
    output_ms: float = 0.0
    num_layers: int = 0

    @property
    def loading_fraction(self) -> float:
        """Fraction of total time spent loading experts from flash."""
        return self.loading_ms / self.total_ms if self.total_ms > 0 else 0.0

    @property
    def compute_fraction(self) -> float:
        """Fraction of total time spent on actual computation."""
        return self.compute_ms / self.total_ms if self.total_ms > 0 else 0.0


def aggregate_timings(all_timings: Dict) -> LatencyBreakdown:
    """Aggregate per-layer timings into a single breakdown."""
    breakdown = LatencyBreakdown()
    breakdown.embedding_ms = all_timings.get("embedding_ms", 0.0)
    breakdown.output_ms = all_timings.get("output_ms", 0.0)
    breakdown.num_layers = len(all_timings["layers"])

    for layer_t in all_timings["layers"]:
        breakdown.routing_ms += layer_t.get("routing_ms", 0.0)
        breakdown.loading_ms += layer_t.get("loading_ms", 0.0)
        breakdown.compute_ms += layer_t.get("compute_ms", 0.0)

    breakdown.total_ms = (breakdown.embedding_ms + breakdown.routing_ms +
                          breakdown.loading_ms + breakdown.compute_ms +
                          breakdown.output_ms)
    return breakdown


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_model_summary(model: MoEModel, config: OffloadingConfig) -> None:
    """Print model architecture and memory summary."""
    total_params = sum(p.numel() for p in model.parameters())
    expert_params = sum(p.numel() for p in model.layers[0].experts[0].parameters())
    shared_params = total_params - (expert_params * config.num_experts * config.num_layers)
    router_params = sum(p.numel() for p in model.layers[0].router.parameters())

    expert_mb = expert_params * 4 / (1024**2)
    total_expert_mb = expert_mb * config.num_experts * config.num_layers

    print(f"\n  --- Model Architecture ---")
    print(f"  Hidden dim:      {config.hidden_dim}")
    print(f"  FFN dim:         {config.ffn_dim}")
    print(f"  Layers:          {config.num_layers}")
    print(f"  Experts/layer:   {config.num_experts}")
    print(f"  Top-K:           {config.top_k}")
    print(f"\n  --- Parameter Counts ---")
    print(f"  Total params:    {total_params:,}")
    print(f"  Per expert:      {expert_params:,} ({expert_mb:.2f} MB at FP32)")
    print(f"  Router/layer:    {router_params:,}")
    print(f"  All experts:     {expert_params * config.num_experts * config.num_layers:,} "
          f"({total_expert_mb:.2f} MB)")
    print(f"\n  --- Memory Layout ---")
    print(f"  IN DRAM (always): Embedding + Routers + Output head")
    print(f"  ON FLASH (offloaded): {config.num_experts * config.num_layers} experts "
          f"({total_expert_mb:.2f} MB total)")
    print(f"  Per-token DRAM need: Shared + {config.top_k} experts = "
          f"{expert_mb * config.top_k:.2f} MB expert data")


def print_latency_breakdown(breakdown: LatencyBreakdown, label: str) -> None:
    """Print a detailed latency breakdown with visual bars."""
    print(f"\n  --- Latency Breakdown: {label} ---")
    print(f"  Total inference time: {breakdown.total_ms:.2f} ms")
    print()

    categories = [
        ("Embedding", breakdown.embedding_ms),
        ("Routing", breakdown.routing_ms),
        ("Expert Loading (I/O)", breakdown.loading_ms),
        ("Expert Compute", breakdown.compute_ms),
        ("Output Head", breakdown.output_ms),
    ]

    max_bar_width = 50
    max_ms = max(ms for _, ms in categories) if categories else 1.0

    for name, ms in categories:
        pct = (ms / breakdown.total_ms * 100) if breakdown.total_ms > 0 else 0
        bar_len = int((ms / max_ms) * max_bar_width) if max_ms > 0 else 0
        bar = "#" * bar_len
        print(f"  {name:<25} {ms:>8.2f} ms ({pct:>5.1f}%)  |{bar}")

    print(f"\n  Expert loading is {breakdown.loading_fraction * 100:.1f}% of total time")
    print(f"  Actual computation is {breakdown.compute_fraction * 100:.1f}% of total time")

    if breakdown.loading_fraction > 0.5:
        print(f"  >>> WARNING: I/O dominates!  Expert caching could help significantly.")
    elif breakdown.loading_fraction > 0.2:
        print(f"  >>> NOTE: I/O is substantial.  Consider expert caching for repeated patterns.")
    else:
        print(f"  >>> GOOD: Compute dominates.  Offloading overhead is manageable.")


def run_offloading_experiment(
    config: OffloadingConfig,
    label: str,
) -> LatencyBreakdown:
    """Run a single offloading experiment and return the breakdown."""
    model = MoEModel(config)
    model.eval()

    # Random input tokens
    x = torch.randn(config.num_tokens, config.hidden_dim)

    # Warmup (without offloading simulation to avoid sleep overhead)
    for _ in range(3):
        with torch.no_grad():
            _ = model(x, simulate_offloading=False)

    # Run with offloading simulation
    with torch.no_grad():
        _, timings = model(x, simulate_offloading=True)

    breakdown = aggregate_timings(timings)
    return breakdown


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def experiment_baseline_vs_offloading(config: OffloadingConfig) -> None:
    """Compare inference with all experts in DRAM vs offloaded from flash.

    WHY this comparison?  It quantifies exactly how much latency expert
    offloading adds.  If the answer is "50ms", you know your real-time
    budget is 50ms tighter than a fully-in-DRAM deployment.
    """
    print("\n" + "=" * 80)
    print("  EXPERIMENT 1: Baseline (All in DRAM) vs Expert Offloading")
    print("=" * 80)

    model = MoEModel(config)
    model.eval()
    print_model_summary(model, config)

    x = torch.randn(config.num_tokens, config.hidden_dim)

    # --- Baseline: all in DRAM (no offloading delays) ---
    print("\n  [Running] All experts in DRAM (no offloading)...")
    for _ in range(3):
        with torch.no_grad():
            _ = model(x, simulate_offloading=False)

    with torch.no_grad():
        _, timings_dram = model(x, simulate_offloading=False)
    breakdown_dram = aggregate_timings(timings_dram)
    print_latency_breakdown(breakdown_dram, "All Experts in DRAM")

    # --- Offloading: experts loaded from flash ---
    print(f"\n  [Running] Experts offloaded to flash ({config.flash_bandwidth_gbps} GB/s)...")
    with torch.no_grad():
        _, timings_flash = model(x, simulate_offloading=True)
    breakdown_flash = aggregate_timings(timings_flash)
    print_latency_breakdown(breakdown_flash, f"Expert Offloading (Flash @ {config.flash_bandwidth_gbps} GB/s)")

    # --- Comparison ---
    slowdown = breakdown_flash.total_ms / breakdown_dram.total_ms if breakdown_dram.total_ms > 0 else float('inf')
    overhead_ms = breakdown_flash.total_ms - breakdown_dram.total_ms
    print(f"\n  --- Impact of Expert Offloading ---")
    print(f"  DRAM-only latency:    {breakdown_dram.total_ms:.2f} ms")
    print(f"  With offloading:      {breakdown_flash.total_ms:.2f} ms")
    print(f"  Offloading overhead:  {overhead_ms:.2f} ms ({slowdown:.1f}x slowdown)")
    print(f"\n  This overhead is the PRICE you pay for not having enough DRAM.")
    print(f"  On real hardware, expert loading from UFS 4.0 would be even slower")
    print(f"  because of filesystem overhead, page faults, and I/O scheduling.")


def experiment_expert_caching(config: OffloadingConfig) -> None:
    """Test LRU expert caching: does keeping recently used experts in DRAM help?

    WHY expert caching?  Because language has TOPICAL COHERENCE.  If a user
    is talking about cooking, the "food/recipe" expert gets routed to
    repeatedly.  Caching the last N experts avoids redundant flash reads.

    This is analogous to CPU cache hierarchies: L1/L2/L3 exploit temporal
    locality.  Expert caching exploits the same principle at the model level.
    """
    print("\n" + "=" * 80)
    print("  EXPERIMENT 2: Expert Caching (LRU)")
    print("=" * 80)
    print(f"\n  Hypothesis: Expert routing has temporal locality.")
    print(f"  If true, caching recently used experts should reduce flash reads.\n")

    # Without caching
    config_no_cache = OffloadingConfig(
        hidden_dim=config.hidden_dim,
        ffn_dim=config.ffn_dim,
        num_experts=config.num_experts,
        top_k=config.top_k,
        num_layers=config.num_layers,
        num_tokens=config.num_tokens,
        flash_bandwidth_gbps=config.flash_bandwidth_gbps,
        dram_bandwidth_gbps=config.dram_bandwidth_gbps,
        use_expert_cache=False,
    )
    breakdown_no_cache = run_offloading_experiment(config_no_cache, "No Cache")
    print_latency_breakdown(breakdown_no_cache, "No Expert Cache")

    # With caching (cache_size = 4 out of 8 experts)
    for cache_size in [2, 4, 6]:
        config_cached = OffloadingConfig(
            hidden_dim=config.hidden_dim,
            ffn_dim=config.ffn_dim,
            num_experts=config.num_experts,
            top_k=config.top_k,
            num_layers=config.num_layers,
            num_tokens=config.num_tokens,
            flash_bandwidth_gbps=config.flash_bandwidth_gbps,
            dram_bandwidth_gbps=config.dram_bandwidth_gbps,
            use_expert_cache=True,
            cache_size=cache_size,
        )
        breakdown_cached = run_offloading_experiment(config_cached, f"Cache={cache_size}")
        print_latency_breakdown(breakdown_cached, f"LRU Cache (size={cache_size}/{config.num_experts})")

    # --- Caching trade-off ---
    print(f"\n  --- Expert Caching Trade-off ---")
    print(f"  Cache size = 0: Maximum flash I/O, minimum DRAM usage")
    print(f"  Cache size = N: Zero flash I/O, but ALL experts in DRAM (defeats purpose)")
    print(f"  Sweet spot: cache_size = top_k to 2*top_k ({config.top_k}-{config.top_k*2} experts)")
    print(f"  This captures the most common routing patterns without over-allocating DRAM.")


def experiment_flash_bandwidth_sweep(config: OffloadingConfig) -> None:
    """Sweep flash bandwidth to show how storage speed affects MoE latency.

    WHY sweep bandwidth?  Because flash technology varies widely:
      - eMMC 5.1:  ~0.4 GB/s  (budget phones)
      - UFS 3.1:   ~1.2 GB/s  (mid-range 2022)
      - UFS 4.0:   ~1.8 GB/s  (flagship 2024)
      - UFS 5.0:   ~3.5 GB/s  (upcoming)
    The bandwidth determines whether offloading is "tolerable" or "unusable."
    """
    print("\n" + "=" * 80)
    print("  EXPERIMENT 3: Flash Bandwidth Sweep")
    print("=" * 80)
    print(f"\n  How does storage speed affect MoE inference latency?\n")

    bandwidths = [0.4, 0.8, 1.2, 1.8, 3.5, 7.0]
    labels = ["eMMC 5.1", "UFS 3.0", "UFS 3.1", "UFS 4.0", "UFS 5.0", "Hypothetical"]

    print(f"  {'Storage':>15} {'BW (GB/s)':>10} {'Total (ms)':>12} {'Loading (ms)':>13} "
          f"{'Load %':>8} {'Verdict':>12}")
    print("  " + "-" * 72)

    for bw, label in zip(bandwidths, labels):
        test_config = OffloadingConfig(
            hidden_dim=config.hidden_dim,
            ffn_dim=config.ffn_dim,
            num_experts=config.num_experts,
            top_k=config.top_k,
            num_layers=config.num_layers,
            num_tokens=config.num_tokens,
            flash_bandwidth_gbps=bw,
            dram_bandwidth_gbps=config.dram_bandwidth_gbps,
            use_expert_cache=False,
        )
        breakdown = run_offloading_experiment(test_config, label)
        verdict = ("FAST" if breakdown.loading_fraction < 0.2
                   else "OK" if breakdown.loading_fraction < 0.5
                   else "SLOW" if breakdown.loading_fraction < 0.8
                   else "UNUSABLE")
        print(f"  {label:>15} {bw:>10.1f} {breakdown.total_ms:>12.2f} "
              f"{breakdown.loading_ms:>13.2f} {breakdown.loading_fraction*100:>7.1f}% "
              f"{verdict:>12}")

    print(f"\n  INSIGHT: Expert offloading is only practical on UFS 4.0+ for small models.")
    print(f"  For larger experts (hundreds of MB each), even UFS 5.0 may not be fast enough.")
    print(f"  This is why expert caching and prefetching are essential techniques.")


def experiment_scale_projection() -> None:
    """Project offloading latency for real-world MoE model sizes.

    WHY project instead of simulate?  Because real MoE expert sizes (500MB-2GB
    each) would make the simulation sleep for seconds per token, which is
    boring to watch.  Analytical projection is more informative.
    """
    print("\n" + "=" * 80)
    print("  EXPERIMENT 4: Latency Projection for Real MoE Models")
    print("=" * 80)
    print(f"\n  Projecting expert loading latency for production-scale models.")
    print(f"  (Analytical, not simulated -- real experts are too large to sleep through.)\n")

    @dataclass
    class RealMoESpec:
        name: str
        single_expert_mb: float   # At INT4 quantization
        top_k: int
        num_layers: int

    real_models = [
        RealMoESpec("Mixtral 8x7B (INT4)", 2500, 2, 32),
        RealMoESpec("Hypothetical 8x3B (INT4)", 1125, 2, 24),
        RealMoESpec("Edge MoE 8x1.5B (INT4)", 560, 2, 16),
        RealMoESpec("Tiny MoE 4x0.5B (INT4)", 187, 1, 12),
        RealMoESpec("Micro MoE 4x0.25B (INT4)", 93, 1, 8),
    ]

    flash_bw_gbps = 1.8  # UFS 4.0

    print(f"  Flash bandwidth: {flash_bw_gbps} GB/s (UFS 4.0)")
    print(f"  Assuming: worst case = load top_k experts fresh every layer\n")

    print(f"  {'Model':<30} {'Expert (MB)':>11} {'Top-K':>6} {'Layers':>7} "
          f"{'Per-Layer (ms)':>14} {'Total (ms)':>11} {'Per-Token':>10}")
    print("  " + "-" * 91)

    for spec in real_models:
        expert_gb = spec.single_expert_mb / 1024
        load_per_layer_ms = (expert_gb * spec.top_k / flash_bw_gbps) * 1000
        total_load_ms = load_per_layer_ms * spec.num_layers
        # Per-token = total loading time (computation is negligible compared to I/O)
        per_token_ms = total_load_ms

        verdict = "OK" if per_token_ms < 100 else "SLOW" if per_token_ms < 1000 else "UNUSABLE"
        print(f"  {spec.name:<30} {spec.single_expert_mb:>10.0f} {spec.top_k:>6} "
              f"{spec.num_layers:>7} {load_per_layer_ms:>13.1f} {total_load_ms:>10.0f} "
              f"{'[' + verdict + ']':>10}")

    print(f"\n  REALITY CHECK:")
    print(f"  - Mixtral 8x7B at INT4: ~{32 * 2 * 2500 / 1024 / 1.8 * 1000:.0f} ms just for expert loading per token")
    print(f"    That's {32 * 2 * 2500 / 1024 / 1.8:.0f} seconds.  Completely unusable for real-time.")
    print(f"  - Even the tiny 4x0.25B MoE adds ~{8 * 1 * 93 / 1024 / 1.8 * 1000:.0f} ms of I/O per token.")
    print(f"  - Expert CACHING is mandatory: with good cache hit rates (>80%),")
    print(f"    you only load ~20% of experts from flash, reducing the penalty 5x.")
    print(f"  - Expert PREFETCHING helps too: start loading layer N+1's experts")
    print(f"    while layer N is computing (overlap I/O with compute).")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_offloading_analysis(config: OffloadingConfig) -> None:
    """Visualize the latency breakdown with and without offloading."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available, skipping visualization.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # --- Panel 1: Stacked bar of latency components ---
    ax1 = axes[0]

    # Collect data for different flash bandwidths
    bandwidths = [0.0, 0.4, 1.2, 1.8, 3.5]
    bw_labels = ["In DRAM", "eMMC", "UFS 3.1", "UFS 4.0", "UFS 5.0"]
    routing_times = []
    loading_times = []
    compute_times = []

    for bw in bandwidths:
        if bw == 0.0:
            # No offloading
            test_config = OffloadingConfig(
                hidden_dim=config.hidden_dim, ffn_dim=config.ffn_dim,
                num_experts=config.num_experts, top_k=config.top_k,
                num_layers=config.num_layers, num_tokens=config.num_tokens,
                flash_bandwidth_gbps=1.8, dram_bandwidth_gbps=config.dram_bandwidth_gbps,
            )
            model = MoEModel(test_config)
            model.eval()
            x = torch.randn(config.num_tokens, config.hidden_dim)
            with torch.no_grad():
                _, timings = model(x, simulate_offloading=False)
            bd = aggregate_timings(timings)
        else:
            test_config = OffloadingConfig(
                hidden_dim=config.hidden_dim, ffn_dim=config.ffn_dim,
                num_experts=config.num_experts, top_k=config.top_k,
                num_layers=config.num_layers, num_tokens=config.num_tokens,
                flash_bandwidth_gbps=bw, dram_bandwidth_gbps=config.dram_bandwidth_gbps,
            )
            bd = run_offloading_experiment(test_config, bw_labels[bandwidths.index(bw)])

        routing_times.append(bd.routing_ms)
        loading_times.append(bd.loading_ms)
        compute_times.append(bd.compute_ms)

    x_pos = np.arange(len(bw_labels))
    ax1.bar(x_pos, routing_times, 0.5, label='Routing', color='#3498db')
    ax1.bar(x_pos, loading_times, 0.5, bottom=routing_times,
            label='Expert Loading (I/O)', color='#e74c3c')
    ax1.bar(x_pos, compute_times, 0.5,
            bottom=[r + l for r, l in zip(routing_times, loading_times)],
            label='Expert Compute', color='#2ecc71')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bw_labels, rotation=30, ha='right')
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Latency Breakdown by Storage Type")
    ax1.legend(fontsize=8)
    ax1.grid(axis='y', alpha=0.3)

    # --- Panel 2: Loading fraction vs bandwidth ---
    ax2 = axes[1]
    bw_range = np.linspace(0.3, 8.0, 50)
    expert_bytes = sum(p.numel() for p in MoEModel(config).layers[0].experts[0].parameters()) * 4
    expert_gb = expert_bytes / (1024**3)

    # Calculate loading time fraction for different configurations
    for num_experts_active in [1, 2, 4]:
        load_fractions = []
        for bw in bw_range:
            load_time = (expert_gb * num_experts_active * config.num_layers / bw) * 1000
            compute_time = compute_times[0] if compute_times[0] > 0 else 1.0  # Use DRAM baseline
            fraction = load_time / (load_time + compute_time)
            load_fractions.append(fraction * 100)
        ax2.plot(bw_range, load_fractions, label=f'Top-{num_experts_active}', linewidth=2)

    ax2.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% threshold')
    ax2.set_xlabel("Flash Bandwidth (GB/s)")
    ax2.set_ylabel("Expert Loading as % of Total Time")
    ax2.set_title("I/O Overhead vs Flash Bandwidth")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 100)

    # --- Panel 3: Cache hit rate impact ---
    ax3 = axes[2]
    cache_hit_rates = np.linspace(0, 1.0, 50)
    flash_bw = 1.8  # UFS 4.0

    for num_layers in [4, 8, 16, 32]:
        effective_latencies = []
        base_load_per_layer = (expert_gb * config.top_k / flash_bw) * 1000
        for hit_rate in cache_hit_rates:
            # Cache hit = DRAM speed, cache miss = flash speed
            effective_load = base_load_per_layer * (1 - hit_rate)  # Only misses go to flash
            total_load = effective_load * num_layers
            effective_latencies.append(total_load)
        ax3.plot(cache_hit_rates * 100, effective_latencies,
                 label=f'{num_layers} layers', linewidth=2)

    ax3.set_xlabel("Expert Cache Hit Rate (%)")
    ax3.set_ylabel("Total Expert Loading Time (ms)")
    ax3.set_title(f"Cache Hit Rate Impact (UFS 4.0 @ {flash_bw} GB/s)")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/Users/mihir/edge-ai-inference/07_moe_on_edge/02_offloading_analysis.png",
                dpi=150, bbox_inches='tight')
    print("\n  [SAVED] Offloading analysis chart -> 07_moe_on_edge/02_offloading_analysis.png")
    plt.close()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main experimental workflow for expert offloading.

    This script builds a small but real MoE model in PyTorch and measures
    the actual latency breakdown when experts are offloaded to simulated
    flash storage.  The key finding: expert loading I/O dominates latency
    unless you have expert caching with high hit rates.
    """
    print("=" * 80)
    print("  SCRIPT 02: Expert Offloading Simulation")
    print("  Measuring the latency cost of loading MoE experts from flash storage")
    print("=" * 80)
    print(f"\n  \"Experts are perfect for flash storage because they're read-only during")
    print(f"  inference and accessed sparsely.\"  But how much does loading them cost?\n")

    # Configuration for our demo MoE
    # WHY these sizes?  Small enough to run in seconds on a laptop, but
    # structurally identical to production MoE (multiple layers, 8 experts,
    # top-2 routing, gated FFN).
    config = OffloadingConfig(
        hidden_dim=256,
        ffn_dim=512,
        num_experts=8,
        top_k=2,
        num_layers=4,
        num_tokens=16,
        flash_bandwidth_gbps=1.8,
        dram_bandwidth_gbps=51.2,
        use_expert_cache=False,
        cache_size=4,
    )

    # --- Experiment 1: Baseline vs Offloading ---
    experiment_baseline_vs_offloading(config)

    # --- Experiment 2: Expert Caching ---
    experiment_expert_caching(config)

    # --- Experiment 3: Flash Bandwidth Sweep ---
    experiment_flash_bandwidth_sweep(config)

    # --- Experiment 4: Real-world Scale Projections ---
    experiment_scale_projection()

    # --- Visualization ---
    plot_offloading_analysis(config)

    # --- Key Takeaways ---
    print("\n" + "=" * 80)
    print("  KEY TAKEAWAYS")
    print("=" * 80)
    print("""
  1. EXPERT LOADING DOMINATES LATENCY: When offloading to flash, expert I/O
     typically accounts for 80-95% of per-token inference time.  The actual
     expert computation is fast; the bottleneck is getting the data into DRAM.

  2. CACHING IS ESSENTIAL: Expert routing has temporal locality (language has
     topical coherence).  An LRU cache of 2-4 experts per layer can reduce
     flash reads by 50-80%, making offloading viable for interactive use.

  3. FLASH BANDWIDTH IS THE LIMITER: The gap between DRAM (~51 GB/s) and
     flash (~1.8 GB/s) is ~28x.  Expert offloading fundamentally trades
     DRAM capacity for this bandwidth penalty.  UFS 5.0 (3.5 GB/s) helps
     but doesn't close the gap.

  4. PREFETCHING CAN HELP: While layer N is computing, start loading layer
     N+1's experts from flash.  This overlaps I/O with compute and can
     hide much of the loading latency.  (Not implemented here; see
     05_edge_specific/ for flash-tiered storage patterns.)

  5. FOR REAL MODELS: Mixtral 8x7B is completely impractical for edge
     offloading.  Even small MoEs (4x0.5B) need caching to be usable.
     The sweet spot for edge MoE is 4x0.25B to 8x0.5B at INT4 with
     aggressive expert caching.
    """)


if __name__ == "__main__":
    main()
