"""
KV-Cache Budget Calculator
==========================
Given a model configuration and device memory budget,
compute the maximum context length, memory breakdown,
and identify the binding constraint.

This is the kind of tool an evaluation engineer uses daily
to answer: "Can this model fit on this device at this context length?"
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    name: str
    num_layers: int
    num_kv_heads: int   # GQA: fewer than query heads. MHA: equal to query heads.
    num_q_heads: int
    head_dim: int
    hidden_dim: int
    vocab_size: int
    params_billions: float

    @property
    def attention_type(self) -> str:
        if self.num_kv_heads == self.num_q_heads:
            return "MHA"
        elif self.num_kv_heads == 1:
            return "MQA"
        else:
            return f"GQA-{self.num_kv_heads}"


@dataclass
class DeviceConfig:
    name: str
    total_ram_gb: float
    available_ram_gb: float     # after OS, apps, etc.
    bandwidth_gb_s: float       # LPDDR bandwidth
    npu_tops: float             # INT8 TOPS


# --- Common model configs ---
LLAMA_3_8B = ModelConfig("Llama-3-8B", 32, 8, 32, 128, 4096, 128256, 8.0)
LLAMA_3_3B = ModelConfig("Llama-3.2-3B", 28, 8, 24, 128, 3072, 128256, 3.2)
LLAMA_3_1B = ModelConfig("Llama-3.2-1B", 16, 8, 16, 128, 2048, 128256, 1.2)
PHI_3_MINI = ModelConfig("Phi-3-mini-4k", 32, 8, 32, 96, 3072, 32064, 3.8)
GEMMA_2B = ModelConfig("Gemma-2B", 18, 1, 8, 256, 2048, 256000, 2.5)

# --- Common device configs ---
SNAPDRAGON_8_ELITE = DeviceConfig("Snapdragon 8 Elite", 16.0, 6.0, 77.0, 45.0)
SNAPDRAGON_8_GEN3 = DeviceConfig("Snapdragon 8 Gen 3", 12.0, 4.5, 51.2, 36.0)
SNAPDRAGON_7_GEN4 = DeviceConfig("Snapdragon 7s Gen 4", 8.0, 3.0, 34.0, 20.0)


DTYPE_BYTES = {"fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5}


def weight_memory_mb(model: ModelConfig, weight_dtype: str = "int8") -> float:
    """Approximate model weight memory in MB."""
    bytes_per_param = DTYPE_BYTES[weight_dtype]
    return model.params_billions * 1e9 * bytes_per_param / (1024**2)


def kv_cache_memory_mb(
    model: ModelConfig,
    seq_length: int,
    batch_size: int = 1,
    cache_dtype: str = "fp16"
) -> float:
    """
    KV-cache memory in MB.
    Formula: 2 * num_layers * num_kv_heads * head_dim * seq_length * batch_size * bytes
    """
    bytes_per_elem = DTYPE_BYTES[cache_dtype]
    total_bytes = (
        2 * model.num_layers * model.num_kv_heads * model.head_dim
        * seq_length * batch_size * bytes_per_elem
    )
    return total_bytes / (1024**2)


def runtime_overhead_mb() -> float:
    """Approximate fixed overhead for QNN runtime, graph metadata, scratch buffers."""
    return 200  # conservative estimate


def max_context_length(
    model: ModelConfig,
    device: DeviceConfig,
    weight_dtype: str = "int8",
    cache_dtype: str = "fp16",
    batch_size: int = 1
) -> int:
    """
    Given a memory budget, what's the maximum context length?
    Solve: weight_mem + kv_cache_mem(seq) + overhead ≤ available_ram
    """
    weight_mem = weight_memory_mb(model, weight_dtype)
    overhead = runtime_overhead_mb()
    available_for_cache = device.available_ram_gb * 1024 - weight_mem - overhead

    if available_for_cache <= 0:
        return 0  # model doesn't even fit

    bytes_per_elem = DTYPE_BYTES[cache_dtype]
    bytes_per_token = (
        2 * model.num_layers * model.num_kv_heads * model.head_dim
        * batch_size * bytes_per_elem
    )
    max_tokens = int(available_for_cache * (1024**2) / bytes_per_token)
    return max_tokens


def decode_bandwidth_bound_tps(
    model: ModelConfig,
    device: DeviceConfig,
    weight_dtype: str = "int8"
) -> float:
    """
    Theoretical max decode tokens/sec if memory-bandwidth-bound.
    Each decode step reads all weights + KV-cache.
    Simplified: assume weight read dominates for short sequences.
    tokens/sec ≈ bandwidth / weight_size
    """
    weight_bytes = model.params_billions * 1e9 * DTYPE_BYTES[weight_dtype]
    return device.bandwidth_gb_s * 1e9 / weight_bytes


def full_report(
    model: ModelConfig,
    device: DeviceConfig,
    target_seq_length: int = 2048,
    weight_dtype: str = "int8",
    cache_dtype: str = "fp16"
):
    """Generate a complete deployment feasibility report."""
    weight_mem = weight_memory_mb(model, weight_dtype)
    cache_mem = kv_cache_memory_mb(model, target_seq_length, cache_dtype=cache_dtype)
    overhead = runtime_overhead_mb()
    total_mem = weight_mem + cache_mem + overhead
    available = device.available_ram_gb * 1024

    max_ctx = max_context_length(model, device, weight_dtype, cache_dtype)
    bw_tps = decode_bandwidth_bound_tps(model, device, weight_dtype)

    fits = total_mem <= available

    print(f"{'='*60}")
    print(f"  {model.name} on {device.name}")
    print(f"  Attention: {model.attention_type} | Weights: {weight_dtype} | Cache: {cache_dtype}")
    print(f"{'='*60}")
    print(f"  Model weights:      {weight_mem:>8.0f} MB")
    print(f"  KV-cache @ {target_seq_length:>5}:  {cache_mem:>8.0f} MB")
    print(f"  Runtime overhead:   {overhead:>8.0f} MB")
    print(f"  ─────────────────────────────")
    print(f"  Total required:     {total_mem:>8.0f} MB")
    print(f"  Available:          {available:>8.0f} MB")
    print(f"  {'✓ FITS' if fits else '✗ DOES NOT FIT'}")
    print(f"")
    print(f"  Max context length: {max_ctx:>8,} tokens")
    print(f"  BW-bound decode:    {bw_tps:>8.1f} tokens/sec (theoretical ceiling)")
    print(f"{'='*60}")
    print()

    return {
        "fits": fits,
        "weight_mb": weight_mem,
        "cache_mb": cache_mem,
        "total_mb": total_mem,
        "max_context": max_ctx,
        "theoretical_tps": bw_tps,
    }


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  KV-CACHE BUDGET CALCULATOR")
    print("  What fits where, and what breaks?")
    print("="*60 + "\n")

    # Sweep across models and devices
    models = [LLAMA_3_1B, LLAMA_3_3B, LLAMA_3_8B]
    devices = [SNAPDRAGON_8_ELITE, SNAPDRAGON_8_GEN3]

    for device in devices:
        for model in models:
            full_report(model, device, target_seq_length=2048)

    # Show the GQA vs MHA impact
    print("\n" + "="*60)
    print("  GQA vs MHA: Impact on KV-Cache")
    print("="*60 + "\n")

    llama_mha = ModelConfig("Llama-3-8B (if MHA)", 32, 32, 32, 128, 4096, 128256, 8.0)
    llama_gqa = LLAMA_3_8B  # already GQA-8

    for seq_len in [512, 1024, 2048, 4096, 8192]:
        mha_cache = kv_cache_memory_mb(llama_mha, seq_len)
        gqa_cache = kv_cache_memory_mb(llama_gqa, seq_len)
        savings = (1 - gqa_cache / mha_cache) * 100
        print(f"  seq={seq_len:>5}: MHA={mha_cache:>7.0f}MB  GQA-8={gqa_cache:>7.0f}MB  savings={savings:.0f}%")

    # Show cache dtype impact
    print(f"\n  KV-cache quantization (Llama-3-8B, seq=4096):")
    for dtype in ["fp32", "fp16", "int8"]:
        cache = kv_cache_memory_mb(LLAMA_3_8B, 4096, cache_dtype=dtype)
        print(f"    {dtype}: {cache:.0f} MB")
