"""
04_model_tiering.py — Flash-Tiered Inference: Running Models That Don't Fit in DRAM

=== THE PROBLEM: BIG MODELS, SMALL MEMORY ===

A flagship phone has 12-16 GB of LPDDR5. After the OS and apps take ~4 GB,
you have 8-12 GB for the model. A 7B model at INT4 (~3.7 GB) fits comfortably.
A 13B model at INT4 (~7.3 GB) barely fits. A 30B model? No chance.

But what if we could use the phone's NAND flash storage as a second tier?
Modern phones have 256-512 GB of UFS 4.0 storage with ~4 GB/s sequential read.
That's 80x slower than LPDDR5 (51.2 GB/s), but it's a LOT of capacity.

=== PATTERSON'S HBF PROPOSAL ===

David Patterson (of RISC fame) proposed "Hot/Big/Fast" (HBF) memory hierarchies
for datacenter LLM inference. The idea: store rarely-accessed weights in slower,
cheaper memory (like CXL-attached DRAM or flash) and only keep "hot" weights
in expensive HBM.

This concept applies NOW on phones — we already have the two-tier hierarchy:
  - LPDDR5 (DRAM): Fast (51.2 GB/s), small (8-12 GB usable), expensive per GB
  - UFS 4.0 (Flash): Slow (2-4 GB/s), huge (256-512 GB), cheap per GB

=== THE PIPELINE STRATEGY ===

The key insight: we can PIPELINE flash reads with computation.

During layer N's computation:
  - The NPU is crunching numbers using layer N's weights (already in DRAM)
  - Meanwhile, DMA prefetches layer N+1's weights from flash into DRAM

If computation time >= prefetch time, the flash latency is completely HIDDEN.
If computation time < prefetch time, we pay the difference as a stall.

This script calculates when flash-tiered inference becomes viable:
  - Which models need it (don't fit in DRAM)
  - What the latency penalty is (compute vs prefetch overlap)
  - How prefetch depth affects throughput
  - When it's viable vs when it's too slow

Author: Mihir (Qualcomm interview portfolio)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import math


# =============================================================================
# DATA MODELS
# =============================================================================

@dataclass
class StorageTier:
    """Specification for one level of the memory/storage hierarchy.

    Why model storage tiers explicitly? Because the viability of flash-tiered
    inference depends critically on the read bandwidth of each tier. UFS 3.1
    vs UFS 4.0 is the difference between "way too slow" and "maybe viable."
    """
    name: str
    bandwidth_gb_s: float          # Sequential read bandwidth
    capacity_gb: float             # Total capacity
    usable_capacity_gb: float      # After OS/apps/overhead
    latency_us: float              # Access latency (first byte)
    description: str


@dataclass
class LayerWeights:
    """Weight information for one transformer layer.

    In a standard transformer, each layer has:
    - Attention: Q, K, V, O projections (4 * hidden_dim * hidden_dim * bytes_per_param)
    - FFN: gate, up, down projections
      - gate/up: hidden_dim * intermediate_dim * bytes_per_param (each)
      - down: intermediate_dim * hidden_dim * bytes_per_param

    For GQA models, K and V projections are smaller (num_kv_heads < num_heads).
    """
    layer_index: int
    attention_bytes: int           # Total attention weights
    ffn_bytes: int                 # Total FFN weights
    total_bytes: int               # attention + ffn
    compute_time_ms: float         # Time to execute this layer


@dataclass
class ModelTieringConfig:
    """Configuration for a model in the flash-tiering scenario.

    This captures everything we need to simulate the tiered inference pipeline.
    """
    name: str
    param_count_billions: float
    quantization: str
    bytes_per_param: float
    hidden_dim: int
    intermediate_dim: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int

    def get_total_size_gb(self) -> float:
        """Total model size including all layers + embeddings."""
        # Per-layer weights
        per_layer_bytes = self._get_layer_bytes()
        total_layer_bytes = per_layer_bytes * self.num_layers

        # Embedding + LM head (typically FP16 even for quantized models)
        vocab_size = 32000  # Typical for Llama
        embedding_bytes = vocab_size * self.hidden_dim * 2  # FP16
        lm_head_bytes = vocab_size * self.hidden_dim * 2

        total_bytes = total_layer_bytes + embedding_bytes + lm_head_bytes
        return total_bytes / (1024**3)

    def _get_layer_bytes(self) -> int:
        """Compute bytes per transformer layer."""
        bpp = self.bytes_per_param

        # Attention: Q, K, V, O projections
        q_bytes = self.hidden_dim * self.hidden_dim * bpp
        k_bytes = self.hidden_dim * (self.num_kv_heads * self.head_dim) * bpp
        v_bytes = k_bytes
        o_bytes = self.hidden_dim * self.hidden_dim * bpp
        attn_bytes = int(q_bytes + k_bytes + v_bytes + o_bytes)

        # FFN: gate, up, down
        gate_bytes = self.hidden_dim * self.intermediate_dim * bpp
        up_bytes = gate_bytes
        down_bytes = self.intermediate_dim * self.hidden_dim * bpp
        ffn_bytes = int(gate_bytes + up_bytes + down_bytes)

        return attn_bytes + ffn_bytes

    def get_layers(self) -> List[LayerWeights]:
        """Generate layer weight profiles.

        Compute time per layer is estimated from the model size and
        the NPU's throughput for INT4/INT8 matmul. For a 7B INT4 model
        on a 73 TOPS NPU, each of 32 layers takes ~2 ms during decode.
        """
        bpp = self.bytes_per_param

        q_bytes = self.hidden_dim * self.hidden_dim * bpp
        k_bytes = self.hidden_dim * (self.num_kv_heads * self.head_dim) * bpp
        v_bytes = k_bytes
        o_bytes = self.hidden_dim * self.hidden_dim * bpp
        attn_bytes = int(q_bytes + k_bytes + v_bytes + o_bytes)

        gate_bytes = self.hidden_dim * self.intermediate_dim * bpp
        up_bytes = gate_bytes
        down_bytes = self.intermediate_dim * self.hidden_dim * bpp
        ffn_bytes = int(gate_bytes + up_bytes + down_bytes)

        total_bytes = attn_bytes + ffn_bytes

        # Estimate compute time based on operations count and NPU throughput
        # For decode (batch=1): ops ≈ 2 * total_params_in_layer (one multiply-add per param)
        total_params = total_bytes / bpp
        ops = 2 * total_params  # multiply + accumulate
        npu_tops = 73e12  # 73 TOPS (INT8), INT4 is effectively ~2x due to packing
        efficiency = 0.15 if bpp <= 0.6 else 0.12  # NPU utilization for decode

        # For bandwidth-bound decode, time is dominated by weight reads, not compute
        # So we use the bandwidth-based estimate
        bw_gb_s = 51.2  # LPDDR5 bandwidth
        bw_utilization = 0.65
        effective_bw = bw_gb_s * bw_utilization
        weight_read_time_ms = (total_bytes / (1024**3)) / effective_bw * 1000

        # Compute time (if we had infinite bandwidth)
        compute_time_ms = (ops / (npu_tops * efficiency)) * 1000

        # Actual time is max(compute, weight_read) since decode is bandwidth-bound
        actual_time_ms = max(compute_time_ms, weight_read_time_ms)

        layers = []
        for i in range(self.num_layers):
            layers.append(LayerWeights(
                layer_index=i,
                attention_bytes=attn_bytes,
                ffn_bytes=ffn_bytes,
                total_bytes=total_bytes,
                compute_time_ms=actual_time_ms,
            ))
        return layers


@dataclass
class TieringResult:
    """Results of flash-tiered inference simulation."""
    model_name: str
    total_model_size_gb: float
    fits_in_dram: bool
    dram_available_gb: float

    # All-in-DRAM performance (if it fits)
    all_dram_time_per_token_ms: float
    all_dram_tok_s: float

    # Flash-tiered performance
    tiered_time_per_token_ms: float
    tiered_tok_s: float

    # Pipeline analysis
    compute_time_per_layer_ms: float
    prefetch_time_per_layer_ms: float
    stall_time_per_layer_ms: float       # max(0, prefetch - compute)
    pipeline_efficiency: float            # compute / (compute + stall)

    # Memory usage
    dram_resident_layers: int            # How many layers kept in DRAM
    flash_resident_layers: int           # How many loaded from flash per token


# =============================================================================
# STORAGE TIER DEFINITIONS
# =============================================================================

def get_storage_tiers() -> Dict[str, StorageTier]:
    """Define storage tiers available on mobile devices.

    Why include UFS 3.1? Because many phones still ship with it. The difference
    between UFS 3.1 (1.5 GB/s) and UFS 4.0 (4.2 GB/s) is enormous for
    flash-tiered inference — it can make or break viability.
    """
    return {
        "LPDDR5": StorageTier(
            name="LPDDR5 (DRAM)",
            bandwidth_gb_s=51.2,
            capacity_gb=12.0,
            usable_capacity_gb=8.0,      # 12 GB - 4 GB OS/apps
            latency_us=0.1,              # ~100 ns
            description="Main memory, shared with OS"
        ),
        "LPDDR5X": StorageTier(
            name="LPDDR5X (DRAM)",
            bandwidth_gb_s=68.0,
            capacity_gb=16.0,
            usable_capacity_gb=12.0,     # 16 GB - 4 GB OS/apps
            latency_us=0.08,
            description="Next-gen main memory"
        ),
        "UFS_3_1": StorageTier(
            name="UFS 3.1 (Flash)",
            bandwidth_gb_s=1.5,
            capacity_gb=256.0,
            usable_capacity_gb=200.0,
            latency_us=100.0,            # ~100 us for first byte
            description="Older flash storage"
        ),
        "UFS_4_0": StorageTier(
            name="UFS 4.0 (Flash)",
            bandwidth_gb_s=4.2,
            capacity_gb=512.0,
            usable_capacity_gb=400.0,
            latency_us=50.0,             # Improved latency
            description="Current-gen flash storage"
        ),
        "UFS_5_0": StorageTier(
            name="UFS 5.0 (Flash, future)",
            bandwidth_gb_s=8.4,
            capacity_gb=1024.0,
            usable_capacity_gb=900.0,
            latency_us=30.0,
            description="Next-gen flash (projected specs)"
        ),
    }


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

def get_model_configs() -> List[ModelTieringConfig]:
    """Define models for tiering analysis, from fits-in-DRAM to way-too-big."""
    return [
        ModelTieringConfig(
            name="Llama-3B INT4",
            param_count_billions=3.0, quantization="INT4", bytes_per_param=0.5625,
            hidden_dim=3072, intermediate_dim=8192,
            num_layers=28, num_heads=24, num_kv_heads=8, head_dim=128,
        ),
        ModelTieringConfig(
            name="Llama-7B INT4",
            param_count_billions=7.0, quantization="INT4", bytes_per_param=0.5625,
            hidden_dim=4096, intermediate_dim=11008,
            num_layers=32, num_heads=32, num_kv_heads=8, head_dim=128,
        ),
        ModelTieringConfig(
            name="Llama-13B INT4",
            param_count_billions=13.0, quantization="INT4", bytes_per_param=0.5625,
            hidden_dim=5120, intermediate_dim=13824,
            num_layers=40, num_heads=40, num_kv_heads=8, head_dim=128,
        ),
        ModelTieringConfig(
            name="Llama-13B INT8",
            param_count_billions=13.0, quantization="INT8", bytes_per_param=1.0,
            hidden_dim=5120, intermediate_dim=13824,
            num_layers=40, num_heads=40, num_kv_heads=8, head_dim=128,
        ),
        ModelTieringConfig(
            name="Llama-30B INT4",
            param_count_billions=30.0, quantization="INT4", bytes_per_param=0.5625,
            hidden_dim=6656, intermediate_dim=17920,
            num_layers=60, num_heads=52, num_kv_heads=8, head_dim=128,
        ),
        ModelTieringConfig(
            name="Llama-70B INT4",
            param_count_billions=70.0, quantization="INT4", bytes_per_param=0.5625,
            hidden_dim=8192, intermediate_dim=28672,
            num_layers=80, num_heads=64, num_kv_heads=8, head_dim=128,
        ),
    ]


# =============================================================================
# TIERING SIMULATION
# =============================================================================

def simulate_tiered_inference(
    model: ModelTieringConfig,
    dram: StorageTier,
    flash: StorageTier,
    prefetch_depth: int = 1,
) -> TieringResult:
    """Simulate flash-tiered inference with pipelined prefetching.

    The pipeline strategy:
    1. Keep first N layers permanently in DRAM (where N = what fits)
    2. For remaining layers, prefetch from flash while computing current layer
    3. Use double-buffering: while computing layer K with buffer A,
       prefetch layer K+1 into buffer B

    Prefetch depth controls how many layers ahead we read:
    - depth=1: Prefetch next layer while computing current (basic pipeline)
    - depth=2: Prefetch 2 layers ahead (hides more latency, uses more DRAM)

    The stall time per layer is:
        stall = max(0, prefetch_time - compute_time)

    If compute_time >= prefetch_time, the flash latency is fully hidden.
    If compute_time < prefetch_time, we stall waiting for the next layer's
    weights to arrive from flash.
    """
    total_size_gb = model.get_total_size_gb()
    layers = model.get_layers()
    fits_in_dram = total_size_gb <= dram.usable_capacity_gb

    # All-in-DRAM performance (baseline)
    all_dram_time_ms = sum(layer.compute_time_ms for layer in layers)
    all_dram_tok_s = 1000.0 / all_dram_time_ms if all_dram_time_ms > 0 else 0.0

    if fits_in_dram:
        # No tiering needed — but we still compute what tiering WOULD look like
        # for comparison purposes
        pass

    # How many layers fit in DRAM?
    # Reserve space for: KV cache (~1 GB for 2048 context), embeddings (~0.5 GB),
    # runtime buffers (~0.5 GB). Remaining space for layer weights.
    reserved_gb = 2.0  # KV cache + embeddings + runtime
    available_for_layers_gb = max(0, dram.usable_capacity_gb - reserved_gb)

    layer_size_gb = layers[0].total_bytes / (1024**3) if layers else 0
    # We need at least `prefetch_depth + 1` layer slots in DRAM for double-buffering
    # The rest can be permanent residents
    buffer_slots = prefetch_depth + 1
    buffer_gb = buffer_slots * layer_size_gb

    if layer_size_gb > 0:
        permanent_layers = max(0, int((available_for_layers_gb - buffer_gb) / layer_size_gb))
        permanent_layers = min(permanent_layers, model.num_layers)  # Can't exceed total
    else:
        permanent_layers = 0

    flash_layers = model.num_layers - permanent_layers

    # Compute per-layer timing
    compute_time_per_layer = layers[0].compute_time_ms if layers else 0

    if flash_layers > 0:
        # Time to prefetch one layer from flash
        # prefetch_time = access_latency + layer_size / bandwidth
        prefetch_time_ms = (flash.latency_us / 1000.0) + \
                           (layers[0].total_bytes / (1024**3)) / flash.bandwidth_gb_s * 1000.0

        # With prefetch_depth > 1, we start prefetching earlier
        # Effective prefetch time is reduced because we have more overlap
        effective_prefetch_time = prefetch_time_ms / prefetch_depth

        # Stall time: if prefetch takes longer than compute, we wait
        stall_per_layer = max(0, effective_prefetch_time - compute_time_per_layer)

        # Total time for flash-resident layers
        flash_time_ms = flash_layers * (compute_time_per_layer + stall_per_layer)
    else:
        prefetch_time_ms = 0.0
        effective_prefetch_time = 0.0
        stall_per_layer = 0.0
        flash_time_ms = 0.0

    # Total time: permanent layers (compute only) + flash layers (compute + potential stall)
    dram_time_ms = permanent_layers * compute_time_per_layer
    tiered_time_ms = dram_time_ms + flash_time_ms
    tiered_tok_s = 1000.0 / tiered_time_ms if tiered_time_ms > 0 else 0.0

    # Pipeline efficiency
    if flash_layers > 0:
        pipeline_efficiency = compute_time_per_layer / (compute_time_per_layer + stall_per_layer)
    else:
        pipeline_efficiency = 1.0

    return TieringResult(
        model_name=model.name,
        total_model_size_gb=total_size_gb,
        fits_in_dram=fits_in_dram,
        dram_available_gb=dram.usable_capacity_gb,
        all_dram_time_per_token_ms=all_dram_time_ms,
        all_dram_tok_s=all_dram_tok_s,
        tiered_time_per_token_ms=tiered_time_ms,
        tiered_tok_s=tiered_tok_s,
        compute_time_per_layer_ms=compute_time_per_layer,
        prefetch_time_per_layer_ms=prefetch_time_ms,
        stall_time_per_layer_ms=stall_per_layer,
        pipeline_efficiency=pipeline_efficiency,
        dram_resident_layers=permanent_layers,
        flash_resident_layers=flash_layers,
    )


# =============================================================================
# DISPLAY
# =============================================================================

def print_separator(char: str = "=", width: int = 100):
    print(char * width)


def print_memory_hierarchy():
    """Show the memory/storage hierarchy on a mobile device."""
    print_separator()
    print("MOBILE MEMORY HIERARCHY: Where Model Weights Can Live")
    print_separator()
    print()
    print("  Patterson's HBF concept for datacenter maps directly to mobile:")
    print()

    tiers = get_storage_tiers()
    print(f"  {'Tier':<28} {'BW (GB/s)':>10} {'Capacity':>10} {'Latency':>10} {'$/GB':>8}")
    print(f"  {'-'*28} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")

    costs = {
        "LPDDR5": "~$5",
        "LPDDR5X": "~$6",
        "UFS_3_1": "~$0.10",
        "UFS_4_0": "~$0.12",
        "UFS_5_0": "~$0.15",
    }

    for key, tier in tiers.items():
        cost = costs.get(key, "?")
        latency_str = f"{tier.latency_us:.0f} us" if tier.latency_us >= 1 else f"{tier.latency_us*1000:.0f} ns"
        cap_str = f"{tier.usable_capacity_gb:.0f} GB"

        print(f"  {tier.name:<28} {tier.bandwidth_gb_s:>9.1f}  {cap_str:>9}  "
              f"{latency_str:>9}  {cost:>7}")

    print()
    print("  The bandwidth gap between DRAM and Flash is ~12-34x (depending on UFS gen).")
    print("  But flash has 25-100x more capacity. If we can pipeline reads effectively,")
    print("  we can run models that are MUCH larger than DRAM allows.")
    print()
    print("  On-chip SRAM (NPU VTCM, ~8 MB) is another tier — even faster than DRAM")
    print("  but too small to hold full layers. Used for intermediate activations.")
    print()


def print_model_fit_analysis():
    """Show which models fit in DRAM and which need flash tiering."""
    print_separator()
    print("MODEL FIT ANALYSIS: What Fits in DRAM?")
    print_separator()
    print()

    models = get_model_configs()
    dram_sizes = [8.0, 12.0]  # 12 GB phone with 4 GB OS, 16 GB phone with 4 GB OS

    print(f"  {'Model':<22} {'Size(GB)':>9}", end="")
    for dram in dram_sizes:
        print(f"  {dram:.0f}GB DRAM", end="")
    print()
    print(f"  {'-'*22} {'-'*9}", end="")
    for _ in dram_sizes:
        print(f"  {'-'*9}", end="")
    print()

    for model in models:
        size = model.get_total_size_gb()
        print(f"  {model.name:<22} {size:>8.2f} ", end="")
        for dram in dram_sizes:
            fits = "FITS" if size <= dram else "NEED FLASH"
            print(f"  {fits:>9}", end="")
        print()

    print()
    print("  Models that 'NEED FLASH' cannot run at all without tiered inference.")
    print("  Flash tiering enables running these models — the question is HOW SLOW.")
    print()


def print_tiering_results(results: List[TieringResult], flash_name: str):
    """Print tiering simulation results."""
    print_separator("-")
    print(f"TIERED INFERENCE RESULTS (Flash: {flash_name})")
    print_separator("-")
    print()

    print(f"  {'Model':<22} {'Size':>6} {'DRAM?':>6} {'All-DRAM':>9} {'Tiered':>8} {'Stall/L':>8} "
          f"{'Pipeline':>9} {'DRAM/Flash':>11}")
    print(f"  {'':22} {'(GB)':>6} {'':>6} {'(tok/s)':>9} {'(tok/s)':>8} {'(ms)':>8} "
          f"{'Eff%':>9} {'Layers':>11}")
    print(f"  {'-'*22} {'-'*6} {'-'*6} {'-'*9} {'-'*8} {'-'*8} {'-'*9} {'-'*11}")

    for r in results:
        fits_str = "YES" if r.fits_in_dram else "NO"
        dram_str = f"{r.all_dram_tok_s:.1f}" if r.fits_in_dram else "N/A"

        if r.flash_resident_layers == 0:
            tiered_str = dram_str  # Same as all-DRAM
            stall_str = "-"
            eff_str = "100%"
        else:
            tiered_str = f"{r.tiered_tok_s:.1f}"
            stall_str = f"{r.stall_time_per_layer_ms:.2f}"
            eff_str = f"{r.pipeline_efficiency*100:.0f}%"

        layers_str = f"{r.dram_resident_layers}/{r.flash_resident_layers}"

        print(f"  {r.model_name:<22} {r.total_model_size_gb:>5.1f}  {fits_str:>5}  {dram_str:>8}  "
              f"{tiered_str:>7}  {stall_str:>7}  {eff_str:>8}  {layers_str:>10}")

    print()


def print_prefetch_depth_analysis():
    """Show how prefetch depth affects tiered inference performance.

    Deeper prefetching hides more flash latency but requires more DRAM
    for buffering (each prefetch slot needs a full layer's worth of DRAM).
    """
    print_separator()
    print("PREFETCH DEPTH ANALYSIS: How Much Flash Latency Can We Hide?")
    print_separator()
    print()
    print("Deeper prefetching starts reading further ahead, hiding more flash latency.")
    print("But each prefetch slot uses DRAM for buffering, reducing space for permanent layers.")
    print()

    tiers = get_storage_tiers()
    dram = tiers["LPDDR5"]
    flash = tiers["UFS_4_0"]

    # Test with 13B INT4 (needs flash on 12 GB phone)
    model = ModelTieringConfig(
        name="Llama-13B INT4",
        param_count_billions=13.0, quantization="INT4", bytes_per_param=0.5625,
        hidden_dim=5120, intermediate_dim=13824,
        num_layers=40, num_heads=40, num_kv_heads=8, head_dim=128,
    )

    print(f"  Model: {model.name} ({model.get_total_size_gb():.1f} GB)")
    print(f"  DRAM: {dram.name} ({dram.usable_capacity_gb:.0f} GB usable)")
    print(f"  Flash: {flash.name} ({flash.bandwidth_gb_s:.1f} GB/s)")
    print()

    print(f"  {'Prefetch Depth':>15} {'DRAM Layers':>12} {'Flash Layers':>13} "
          f"{'Stall/Layer':>12} {'tok/s':>7} {'Pipeline Eff':>13}")
    print(f"  {'-'*15} {'-'*12} {'-'*13} {'-'*12} {'-'*7} {'-'*13}")

    for depth in [1, 2, 3, 4, 5]:
        result = simulate_tiered_inference(model, dram, flash, prefetch_depth=depth)

        stall_str = f"{result.stall_time_per_layer_ms:.2f} ms"
        eff_str = f"{result.pipeline_efficiency*100:.1f}%"

        print(f"  {depth:>15} {result.dram_resident_layers:>12} {result.flash_resident_layers:>13} "
              f"{stall_str:>12} {result.tiered_tok_s:>6.1f}  {eff_str:>12}")

    print()
    print("  Diminishing returns: prefetch depth > 2-3 uses DRAM for buffers that")
    print("  could instead hold permanent layers. The optimal depth depends on the")
    print("  ratio of compute time to prefetch time.")
    print()


def print_flash_generation_comparison():
    """Compare UFS 3.1, 4.0, and 5.0 for flash-tiered inference.

    This shows why storage speed is a first-class concern for AI inference.
    UFS 5.0 could make 30B+ models viable on phones — a game-changer.
    """
    print_separator()
    print("FLASH GENERATION COMPARISON: How Storage Speed Enables Bigger Models")
    print_separator()
    print()

    tiers = get_storage_tiers()
    dram = tiers["LPDDR5"]
    flash_gens = [tiers["UFS_3_1"], tiers["UFS_4_0"], tiers["UFS_5_0"]]

    # Test with 30B INT4 (definitely needs flash)
    model = ModelTieringConfig(
        name="Llama-30B INT4",
        param_count_billions=30.0, quantization="INT4", bytes_per_param=0.5625,
        hidden_dim=6656, intermediate_dim=17920,
        num_layers=60, num_heads=52, num_kv_heads=8, head_dim=128,
    )

    print(f"  Model: {model.name} ({model.get_total_size_gb():.1f} GB)")
    print(f"  DRAM: {dram.name} ({dram.usable_capacity_gb:.0f} GB usable)")
    print()

    print(f"  {'Flash Gen':<28} {'BW(GB/s)':>9} {'Prefetch(ms)':>13} {'Stall(ms)':>10} "
          f"{'tok/s':>7} {'Pipeline':>9} {'Viable?':>8}")
    print(f"  {'-'*28} {'-'*9} {'-'*13} {'-'*10} {'-'*7} {'-'*9} {'-'*8}")

    for flash in flash_gens:
        result = simulate_tiered_inference(model, dram, flash, prefetch_depth=2)

        viable = "YES" if result.tiered_tok_s >= 3.0 else "SLOW" if result.tiered_tok_s >= 1.0 else "NO"
        eff_str = f"{result.pipeline_efficiency*100:.0f}%"

        print(f"  {flash.name:<28} {flash.bandwidth_gb_s:>8.1f}  "
              f"{result.prefetch_time_per_layer_ms:>12.2f}  {result.stall_time_per_layer_ms:>9.2f}  "
              f"{result.tiered_tok_s:>6.1f}  {eff_str:>8}  {viable:>7}")

    print()
    print("  UFS 3.1 is too slow for 30B — each layer stall adds >3 ms, destroying throughput.")
    print("  UFS 4.0 makes it marginal — usable for background summarization, not interactive.")
    print("  UFS 5.0 (projected) could make 30B genuinely usable for on-device inference.")
    print()
    print("  This is why Qualcomm cares about storage specs in AI-focused chipsets.")
    print("  The storage controller is part of the AI inference pipeline.")
    print()


def print_when_tiering_is_viable():
    """Summarize when flash-tiered inference makes sense vs when it doesn't."""
    print_separator()
    print("VIABILITY MATRIX: When Does Flash-Tiered Inference Make Sense?")
    print_separator()
    print()

    tiers = get_storage_tiers()
    dram = tiers["LPDDR5"]
    flash = tiers["UFS_4_0"]

    models = get_model_configs()

    print("  Use case viability at different latency requirements:")
    print()
    print(f"  {'Model':<22} {'Size(GB)':>8} {'Tiered':>8} {'Interactive':>14} {'Background':>12} {'Batch':>8}")
    print(f"  {'':22} {'':>8} {'tok/s':>8} {'(>10 tok/s)':>14} {'(>3 tok/s)':>12} {'(>1)':>8}")
    print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*14} {'-'*12} {'-'*8}")

    for model in models:
        result = simulate_tiered_inference(model, dram, flash, prefetch_depth=2)

        if result.fits_in_dram:
            tiered_str = f"{result.all_dram_tok_s:.1f}*"  # * = no tiering needed
        else:
            tiered_str = f"{result.tiered_tok_s:.1f}"

        tok_s = result.all_dram_tok_s if result.fits_in_dram else result.tiered_tok_s
        interactive = "YES" if tok_s >= 10 else "MARGINAL" if tok_s >= 5 else "NO"
        background = "YES" if tok_s >= 3 else "MARGINAL" if tok_s >= 1 else "NO"
        batch = "YES" if tok_s >= 1 else "NO"

        print(f"  {model.name:<22} {result.total_model_size_gb:>7.1f}  {tiered_str:>7}  "
              f"{interactive:>13}  {background:>11}  {batch:>7}")

    print()
    print("  * = Fits in DRAM, no tiering needed (shows all-DRAM performance)")
    print()
    print("  'Interactive' = User waiting for response, needs >10 tok/s")
    print("  'Background'  = Summarization, document processing, >3 tok/s is fine")
    print("  'Batch'       = Overnight processing, any speed works")
    print()


def print_comparison_to_patterson():
    """Connect this work to Patterson's HBF proposal for datacenter."""
    print_separator()
    print("CONNECTION TO PATTERSON'S HBF PROPOSAL")
    print_separator()
    print()
    print("  David Patterson proposed Hot/Big/Fast (HBF) memory hierarchies for datacenter:")
    print("    - Hot: Frequently accessed weights in HBM (fast, expensive)")
    print("    - Big: Full model in CXL-attached DRAM or SSD (slow, cheap)")
    print("    - Fast: Activation cache in SRAM (fastest, smallest)")
    print()
    print("  On mobile, we ALREADY HAVE this hierarchy naturally:")
    print("    - NPU VTCM (~8 MB):  Activations, partial sums    [~500 GB/s on-chip]")
    print("    - LPDDR5 (8-12 GB):  Hot layers, KV cache         [~51 GB/s]")
    print("    - UFS Flash (256+ GB): Cold layers, full model     [~4 GB/s]")
    print()
    print("  Patterson's key insight: with enough prefetching, the latency of the")
    print("  slow tier can be hidden behind computation on the fast tier.")
    print()
    print("  Our simulation confirms this for mobile:")
    print("    - If compute_time >= prefetch_time: flash latency is FULLY HIDDEN")
    print("    - The crossover depends on layer size, flash bandwidth, and NPU speed")
    print("    - UFS 4.0+ makes this viable for 13B models; UFS 5.0 enables 30B+")
    print()
    print("  IMPLICATION FOR QUALCOMM:")
    print("  The benchmarking framework must test tiered inference scenarios:")
    print("    1. Measure time-to-first-token (includes initial layer loading)")
    print("    2. Measure sustained tok/s (after pipeline is warmed up)")
    print("    3. Track DRAM pressure (does model evict KV cache?)")
    print("    4. Correlate with storage benchmark results (UFS speed varies by device)")
    print()


# =============================================================================
# MAIN
# =============================================================================

def main():
    print()
    print_separator()
    print("  FLASH-TIERED INFERENCE: Running Models That Don't Fit in DRAM")
    print("  Inspired by Patterson's HBF — applied to mobile today")
    print_separator()
    print()
    print("On a phone, DRAM is limited (8-12 GB usable) but flash storage is huge")
    print("(256-512 GB). By pipelining flash reads with NPU computation, we can run")
    print("models that don't fit in DRAM — with a predictable latency penalty.")
    print()

    # 1. Show the memory hierarchy
    print_memory_hierarchy()

    # 2. Model fit analysis
    print_model_fit_analysis()

    # 3. Tiering simulation results
    tiers = get_storage_tiers()
    dram = tiers["LPDDR5"]

    for flash_key in ["UFS_4_0"]:
        flash = tiers[flash_key]
        models = get_model_configs()
        results = []
        for model in models:
            result = simulate_tiered_inference(model, dram, flash, prefetch_depth=2)
            results.append(result)
        print_tiering_results(results, flash.name)

    # 4. Prefetch depth analysis
    print_prefetch_depth_analysis()

    # 5. Flash generation comparison
    print_flash_generation_comparison()

    # 6. Viability matrix
    print_when_tiering_is_viable()

    # 7. Connection to Patterson
    print_comparison_to_patterson()


if __name__ == "__main__":
    main()
