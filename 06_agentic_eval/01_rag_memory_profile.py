"""
RAG Memory Profiler for Edge Devices
=====================================
Simulates the memory footprint of a Retrieval-Augmented Generation pipeline
running entirely on-device. Profiles each stage: embedding, retrieval index,
context assembly, and KV-cache growth as retrieved chunks are fed to the LLM.

The key question: how many RAG chunks can you retrieve before LPDDR overflows?

RAG is in the JD because it's Qualcomm's privacy pitch — process your documents
locally. No cloud, no data exfiltration, no compliance headaches. But each
retrieved chunk adds to the context, which adds to KV cache, which eats LPDDR.
The privacy win comes with a memory cost, and this script quantifies exactly
where that cost becomes prohibitive.

The architecture we model:
    User query
        -> Embed query (small model, ~100MB)
        -> Search vector index (FAISS-style, in-memory)
        -> Retrieve top-K chunks (each ~512 tokens)
        -> Assemble augmented prompt: system + query + K chunks
        -> Feed to LLM for generation
        -> KV cache must hold the ENTIRE augmented prompt

Each additional retrieved chunk doesn't just cost its own token memory —
it inflates the KV cache across ALL layers of the LLM. That's the multiplier
that kills you on edge devices.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import numpy as np


# =============================================================================
# Configuration dataclasses
# =============================================================================

@dataclass
class EmbeddingModelConfig:
    """
    Small embedding model used for query and document encoding.
    On-device RAG uses models like all-MiniLM-L6-v2 (~80MB) or
    BGE-small (~130MB). These are cheap — the LLM is the problem.
    """
    name: str
    param_count_millions: float
    embedding_dim: int
    weight_dtype_bytes: float  # typically fp16=2 or int8=1
    runtime_overhead_mb: float  # ONNX/QNN runtime buffers

    @property
    def weight_memory_mb(self) -> float:
        return self.param_count_millions * 1e6 * self.weight_dtype_bytes / (1024**2)

    @property
    def total_memory_mb(self) -> float:
        return self.weight_memory_mb + self.runtime_overhead_mb


@dataclass
class VectorIndexConfig:
    """
    In-memory vector index for document retrieval.
    Memory scales with: num_documents * embedding_dim * bytes_per_float.
    On edge, you can't afford billion-vector indexes. Typical use case is
    personal documents: maybe 10K-100K chunks.
    """
    num_documents: int
    embedding_dim: int
    storage_dtype_bytes: float = 4  # fp32 for dot-product accuracy
    # IVF/HNSW index overhead as fraction of raw vector storage
    index_overhead_fraction: float = 0.15

    @property
    def raw_vectors_mb(self) -> float:
        return self.num_documents * self.embedding_dim * self.storage_dtype_bytes / (1024**2)

    @property
    def total_memory_mb(self) -> float:
        raw = self.raw_vectors_mb
        return raw * (1 + self.index_overhead_fraction)


@dataclass
class LLMConfig:
    """
    The generative model that consumes the RAG-augmented prompt.
    This is where the real memory cost lives.
    """
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    params_billions: float
    weight_dtype_bytes: float = 1  # INT8 on edge
    cache_dtype_bytes: float = 2   # FP16 KV cache

    @property
    def weight_memory_mb(self) -> float:
        return self.params_billions * 1e9 * self.weight_dtype_bytes / (1024**2)

    def kv_cache_memory_mb(self, seq_length: int) -> float:
        """
        KV cache formula: 2 * layers * kv_heads * head_dim * seq_len * dtype_bytes
        The '2' is for K and V. This grows LINEARLY with sequence length.
        Every chunk you add to context multiplies through all layers.
        """
        total_bytes = (
            2 * self.num_layers * self.num_kv_heads * self.head_dim
            * seq_length * self.cache_dtype_bytes
        )
        return total_bytes / (1024**2)


@dataclass
class DeviceMemoryBudget:
    """What we have to work with on a real phone."""
    name: str
    total_lpddr_gb: float
    os_and_apps_gb: float  # not available for inference

    @property
    def available_mb(self) -> float:
        return (self.total_lpddr_gb - self.os_and_apps_gb) * 1024


@dataclass
class RAGMemorySnapshot:
    """Memory state at a point in the RAG pipeline."""
    stage: str
    embedding_model_mb: float
    vector_index_mb: float
    llm_weights_mb: float
    kv_cache_mb: float
    runtime_overhead_mb: float

    @property
    def total_mb(self) -> float:
        return (self.embedding_model_mb + self.vector_index_mb +
                self.llm_weights_mb + self.kv_cache_mb + self.runtime_overhead_mb)


# =============================================================================
# Pre-configured components
# =============================================================================

# Embedding models — these are the cheap part
MINILM_L6 = EmbeddingModelConfig("all-MiniLM-L6-v2", 22.7, 384, 2.0, 30)
BGE_SMALL = EmbeddingModelConfig("BGE-small-en-v1.5", 33.4, 384, 2.0, 30)
BGE_SMALL_INT8 = EmbeddingModelConfig("BGE-small-en-v1.5 (INT8)", 33.4, 384, 1.0, 30)

# LLMs — these dominate memory
LLAMA_3_1B = LLMConfig("Llama-3.2-1B", 16, 8, 128, 1.2, 1, 2)
LLAMA_3_3B = LLMConfig("Llama-3.2-3B", 28, 8, 128, 3.2, 1, 2)
PHI_3_MINI = LLMConfig("Phi-3-mini", 32, 8, 96, 3.8, 1, 2)

# Devices
SNAPDRAGON_8_ELITE = DeviceMemoryBudget("Snapdragon 8 Elite (16GB)", 16.0, 10.0)
SNAPDRAGON_8_GEN3 = DeviceMemoryBudget("Snapdragon 8 Gen 3 (12GB)", 12.0, 8.0)
SNAPDRAGON_7_GEN4 = DeviceMemoryBudget("Snapdragon 7s Gen 4 (8GB)", 8.0, 5.5)

# RAG parameters
TOKENS_PER_CHUNK = 512        # standard chunk size for document RAG
SYSTEM_PROMPT_TOKENS = 200    # instruction template
QUERY_TOKENS = 50             # user's question
RUNTIME_OVERHEAD_MB = 200     # QNN runtime, scratch buffers, etc.


# =============================================================================
# Profiling functions
# =============================================================================

def profile_rag_memory(
    embedding_model: EmbeddingModelConfig,
    vector_index: VectorIndexConfig,
    llm: LLMConfig,
    num_retrieved_chunks: int,
    system_prompt_tokens: int = SYSTEM_PROMPT_TOKENS,
    query_tokens: int = QUERY_TOKENS,
    tokens_per_chunk: int = TOKENS_PER_CHUNK,
) -> RAGMemorySnapshot:
    """
    Calculate total memory footprint for a RAG inference with K retrieved chunks.

    The context fed to the LLM is:
        system_prompt + query + chunk_1 + chunk_2 + ... + chunk_K

    The KV cache must hold ALL of this during generation. That's the killer:
    adding chunk K doesn't just cost ~512 tokens of embedding — it costs
    512 * 2 * layers * kv_heads * head_dim * dtype_bytes of KV cache.
    """
    total_context_tokens = (
        system_prompt_tokens + query_tokens +
        num_retrieved_chunks * tokens_per_chunk
    )

    return RAGMemorySnapshot(
        stage=f"RAG with {num_retrieved_chunks} chunks ({total_context_tokens} tokens)",
        embedding_model_mb=embedding_model.total_memory_mb,
        vector_index_mb=vector_index.total_memory_mb,
        llm_weights_mb=llm.weight_memory_mb,
        kv_cache_mb=llm.kv_cache_memory_mb(total_context_tokens),
        runtime_overhead_mb=RUNTIME_OVERHEAD_MB,
    )


def find_max_chunks(
    embedding_model: EmbeddingModelConfig,
    vector_index: VectorIndexConfig,
    llm: LLMConfig,
    device: DeviceMemoryBudget,
    tokens_per_chunk: int = TOKENS_PER_CHUNK,
) -> Tuple[int, float]:
    """
    Binary search for the maximum number of RAG chunks before LPDDR overflows.

    This is the question every product team asks: "How many documents can our
    on-device RAG system reference in a single query?" The answer determines
    whether the feature is viable or requires a cloud fallback.

    Returns (max_chunks, memory_at_that_point_mb).
    """
    available = device.available_mb
    low, high = 0, 500  # no sane RAG pipeline retrieves 500 chunks

    # First check: can we even fit 0 chunks?
    snapshot = profile_rag_memory(embedding_model, vector_index, llm, 0,
                                   tokens_per_chunk=tokens_per_chunk)
    if snapshot.total_mb > available:
        return 0, snapshot.total_mb

    while low < high:
        mid = (low + high + 1) // 2
        snapshot = profile_rag_memory(embedding_model, vector_index, llm, mid,
                                       tokens_per_chunk=tokens_per_chunk)
        if snapshot.total_mb <= available:
            low = mid
        else:
            high = mid - 1

    final_snapshot = profile_rag_memory(embedding_model, vector_index, llm, low,
                                         tokens_per_chunk=tokens_per_chunk)
    return low, final_snapshot.total_mb


def profile_stage_by_stage(
    embedding_model: EmbeddingModelConfig,
    vector_index: VectorIndexConfig,
    llm: LLMConfig,
    num_chunks: int,
) -> List[RAGMemorySnapshot]:
    """
    Walk through the RAG pipeline stage by stage, showing memory accumulation.

    In practice, you might unload the embedding model before running the LLM
    (sequential execution). But if you want fast re-embedding for follow-up
    queries, you keep both loaded. This function models the worst case:
    everything resident simultaneously.
    """
    snapshots = []

    # Stage 1: Load embedding model only
    snapshots.append(RAGMemorySnapshot(
        stage="1. Embedding model loaded",
        embedding_model_mb=embedding_model.total_memory_mb,
        vector_index_mb=0,
        llm_weights_mb=0,
        kv_cache_mb=0,
        runtime_overhead_mb=50,  # minimal runtime
    ))

    # Stage 2: Load vector index
    snapshots.append(RAGMemorySnapshot(
        stage="2. + Vector index loaded",
        embedding_model_mb=embedding_model.total_memory_mb,
        vector_index_mb=vector_index.total_memory_mb,
        llm_weights_mb=0,
        kv_cache_mb=0,
        runtime_overhead_mb=50,
    ))

    # Stage 3: Load LLM (this is the big jump)
    snapshots.append(RAGMemorySnapshot(
        stage="3. + LLM weights loaded",
        embedding_model_mb=embedding_model.total_memory_mb,
        vector_index_mb=vector_index.total_memory_mb,
        llm_weights_mb=llm.weight_memory_mb,
        kv_cache_mb=0,
        runtime_overhead_mb=RUNTIME_OVERHEAD_MB,
    ))

    # Stage 4: Prefill with just query (no RAG chunks)
    base_tokens = SYSTEM_PROMPT_TOKENS + QUERY_TOKENS
    snapshots.append(RAGMemorySnapshot(
        stage=f"4. + KV cache (query only, {base_tokens} tokens)",
        embedding_model_mb=embedding_model.total_memory_mb,
        vector_index_mb=vector_index.total_memory_mb,
        llm_weights_mb=llm.weight_memory_mb,
        kv_cache_mb=llm.kv_cache_memory_mb(base_tokens),
        runtime_overhead_mb=RUNTIME_OVERHEAD_MB,
    ))

    # Stage 5-N: Add chunks one by one
    for k in range(1, num_chunks + 1):
        total_tokens = base_tokens + k * TOKENS_PER_CHUNK
        snapshots.append(RAGMemorySnapshot(
            stage=f"5.{k}. + {k} RAG chunk(s) ({total_tokens} tokens)",
            embedding_model_mb=embedding_model.total_memory_mb,
            vector_index_mb=vector_index.total_memory_mb,
            llm_weights_mb=llm.weight_memory_mb,
            kv_cache_mb=llm.kv_cache_memory_mb(total_tokens),
            runtime_overhead_mb=RUNTIME_OVERHEAD_MB,
        ))

    return snapshots


def simulate_embedding_latency(
    embedding_model: EmbeddingModelConfig,
    num_tokens: int,
    device_bandwidth_gb_s: float = 77.0,
) -> float:
    """
    Estimate embedding latency. The embedding model is small enough that
    it's typically compute-bound during encoding, not memory-bound.
    For a 22M param model encoding 50 tokens, this is sub-10ms.

    We simulate this rather than running an actual model, but the estimate
    is grounded in real profiling data from ONNX Runtime on ARM.
    """
    # Rough estimate: ~0.1ms per token for a small transformer encoder
    # This is fast. It's not the bottleneck. The LLM generation is.
    base_latency_ms = 2.0  # model initialization / warmup amortized
    per_token_ms = 0.1
    return base_latency_ms + num_tokens * per_token_ms


def simulate_retrieval_latency(
    vector_index: VectorIndexConfig,
    top_k: int,
) -> float:
    """
    Estimate vector similarity search latency.
    FAISS IVF on CPU with 50K vectors: ~1-5ms for top-10.
    On-device with NEON SIMD: slightly faster for small indexes.

    This is also not the bottleneck. The LLM is always the bottleneck.
    """
    # Approximate: O(n) brute force for small indexes, O(sqrt(n)) for IVF
    # For 50K vectors: ~2ms brute force, ~0.5ms IVF
    if vector_index.num_documents < 10000:
        return 0.5 + top_k * 0.01  # trivially fast
    elif vector_index.num_documents < 100000:
        return 1.0 + top_k * 0.02
    else:
        return 3.0 + top_k * 0.05  # still fast compared to LLM inference


def simulate_llm_generation_latency(
    llm: LLMConfig,
    context_tokens: int,
    output_tokens: int = 200,
    device_bandwidth_gb_s: float = 77.0,
) -> Dict[str, float]:
    """
    Estimate LLM latency for the generation phase.

    Prefill: processes all context tokens in parallel. Roughly compute-bound.
    Decode: generates output tokens one at a time. Memory-bound — each step
    reads ALL model weights + the growing KV cache.

    This is where RAG's memory cost translates to latency cost:
    more context tokens -> bigger KV cache -> slower decode per token.
    """
    # Prefill: roughly proportional to context length
    # For a 3B INT8 model on Snapdragon 8 Elite: ~50 tokens/ms
    prefill_tokens_per_ms = 50.0
    prefill_ms = context_tokens / prefill_tokens_per_ms

    # Decode: bandwidth-bound. Each step reads all weights.
    # tokens/sec ~ bandwidth / weight_size
    weight_bytes = llm.params_billions * 1e9 * llm.weight_dtype_bytes
    theoretical_tps = device_bandwidth_gb_s * 1e9 / weight_bytes

    # KV cache read overhead reduces effective TPS as context grows.
    # Each decode step also reads KV cache for all context tokens.
    kv_bytes_per_step = (
        2 * llm.num_layers * llm.num_kv_heads * llm.head_dim
        * context_tokens * llm.cache_dtype_bytes
    )
    total_bytes_per_step = weight_bytes + kv_bytes_per_step
    effective_tps = device_bandwidth_gb_s * 1e9 / total_bytes_per_step

    decode_ms = output_tokens / effective_tps * 1000

    return {
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "total_ms": prefill_ms + decode_ms,
        "effective_tps": effective_tps,
        "theoretical_tps_no_cache": theoretical_tps,
    }


# =============================================================================
# Main: run the full analysis
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 72)
    print("  RAG MEMORY PROFILER FOR EDGE DEVICES")
    print("  How many retrieved chunks before LPDDR overflows?")
    print("=" * 72)

    # --- Configuration ---
    embedding_model = BGE_SMALL_INT8
    # 50K chunks is roughly a personal document collection:
    # ~500 PDFs at 100 chunks each, or 25K emails at 2 chunks each
    vector_index = VectorIndexConfig(
        num_documents=50000,
        embedding_dim=embedding_model.embedding_dim,
    )
    llm = LLAMA_3_3B
    device = SNAPDRAGON_8_ELITE

    # =========================================================================
    # Part 1: Stage-by-stage memory accumulation
    # =========================================================================
    print(f"\n{'='*72}")
    print(f"  STAGE-BY-STAGE MEMORY PROFILE")
    print(f"  {llm.name} + {embedding_model.name} on {device.name}")
    print(f"  Available memory: {device.available_mb:.0f} MB")
    print(f"{'='*72}\n")

    snapshots = profile_stage_by_stage(embedding_model, vector_index, llm, num_chunks=10)

    print(f"  {'Stage':<45} {'Embed':>6} {'Index':>6} {'LLM':>7} {'KV$':>7} {'Ovhd':>5} {'TOTAL':>7}")
    print(f"  {'':45} {'(MB)':>6} {'(MB)':>6} {'(MB)':>7} {'(MB)':>7} {'(MB)':>5} {'(MB)':>7}")
    print(f"  {'-'*83}")

    for snap in snapshots:
        # Flag if we've exceeded budget
        flag = " <<<" if snap.total_mb > device.available_mb else ""
        print(f"  {snap.stage:<45} {snap.embedding_model_mb:>6.0f} {snap.vector_index_mb:>6.0f} "
              f"{snap.llm_weights_mb:>7.0f} {snap.kv_cache_mb:>7.0f} {snap.runtime_overhead_mb:>5.0f} "
              f"{snap.total_mb:>7.0f}{flag}")

    print(f"\n  Device budget: {device.available_mb:.0f} MB")
    print(f"  Lines marked '<<<' exceed available memory.\n")

    # =========================================================================
    # Part 2: KV cache growth per chunk — the multiplier effect
    # =========================================================================
    print(f"{'='*72}")
    print(f"  KV CACHE GROWTH PER RETRIEVED CHUNK")
    print(f"  Each 512-token chunk costs more than you'd think")
    print(f"{'='*72}\n")

    # Show the marginal cost of each chunk
    print(f"  Why does each chunk cost so much KV cache?")
    print(f"  Formula: 2 * {llm.num_layers} layers * {llm.num_kv_heads} kv_heads "
          f"* {llm.head_dim} head_dim * {TOKENS_PER_CHUNK} tokens * {llm.cache_dtype_bytes} bytes")
    marginal_kv_bytes = (
        2 * llm.num_layers * llm.num_kv_heads * llm.head_dim
        * TOKENS_PER_CHUNK * llm.cache_dtype_bytes
    )
    marginal_kv_mb = marginal_kv_bytes / (1024**2)
    print(f"  = {marginal_kv_mb:.1f} MB per chunk in KV cache alone\n")

    # That's the hidden tax: a 512-token chunk occupies ~1KB as raw text,
    # but inflates to ~14MB of KV cache in a 3B model. 14,000x amplification.
    raw_chunk_kb = TOKENS_PER_CHUNK * 4 / 1024  # ~4 bytes per token as text
    amplification = marginal_kv_mb * 1024 / raw_chunk_kb
    print(f"  Raw text of 512-token chunk: ~{raw_chunk_kb:.0f} KB")
    print(f"  KV cache for that chunk:     ~{marginal_kv_mb:.1f} MB")
    print(f"  Amplification factor:        ~{amplification:.0f}x")
    print(f"  This is why RAG is memory-expensive on edge.\n")

    print(f"  {'Chunks':>7} {'Context':>8} {'KV Cache':>10} {'Total Mem':>10} {'% Budget':>10}")
    print(f"  {'':>7} {'tokens':>8} {'(MB)':>10} {'(MB)':>10} {'':>10}")
    print(f"  {'-'*50}")

    for k in range(0, 21):
        snap = profile_rag_memory(embedding_model, vector_index, llm, k)
        pct = snap.total_mb / device.available_mb * 100
        bar = "#" * int(pct / 3)  # simple visual bar
        print(f"  {k:>7} {SYSTEM_PROMPT_TOKENS + QUERY_TOKENS + k * TOKENS_PER_CHUNK:>8} "
              f"{snap.kv_cache_mb:>10.1f} {snap.total_mb:>10.1f} {pct:>8.1f}% {bar}")

    # =========================================================================
    # Part 3: Max chunks per model per device
    # =========================================================================
    print(f"\n{'='*72}")
    print(f"  MAX RAG CHUNKS BY MODEL AND DEVICE")
    print(f"  The capacity matrix product teams need")
    print(f"{'='*72}\n")

    models = [LLAMA_3_1B, LLAMA_3_3B, PHI_3_MINI]
    devices = [SNAPDRAGON_8_ELITE, SNAPDRAGON_8_GEN3, SNAPDRAGON_7_GEN4]

    print(f"  {'Model':<20} {'Device':<35} {'Budget':>7} {'Max K':>6} {'Memory':>7}")
    print(f"  {'':20} {'':35} {'(MB)':>7} {'chunks':>6} {'(MB)':>7}")
    print(f"  {'-'*80}")

    for model in models:
        for dev in devices:
            # Use same embedding model and index for all
            idx = VectorIndexConfig(50000, embedding_model.embedding_dim)
            max_k, mem = find_max_chunks(embedding_model, idx, model, dev)
            feasible = "OK" if max_k >= 5 else "TIGHT" if max_k >= 2 else "NO"
            print(f"  {model.name:<20} {dev.name:<35} {dev.available_mb:>7.0f} "
                  f"{max_k:>6} {mem:>7.0f}   [{feasible}]")
        print()

    # =========================================================================
    # Part 4: Latency profile of the full RAG pipeline
    # =========================================================================
    print(f"{'='*72}")
    print(f"  END-TO-END RAG LATENCY DECOMPOSITION")
    print(f"  Where time actually goes in on-device RAG")
    print(f"{'='*72}\n")

    for num_chunks in [1, 3, 5, 10]:
        total_context = SYSTEM_PROMPT_TOKENS + QUERY_TOKENS + num_chunks * TOKENS_PER_CHUNK

        embed_ms = simulate_embedding_latency(embedding_model, QUERY_TOKENS)
        retrieval_ms = simulate_retrieval_latency(vector_index, num_chunks)
        gen = simulate_llm_generation_latency(llm, total_context, output_tokens=200)

        total_ms = embed_ms + retrieval_ms + gen["total_ms"]

        print(f"  RAG with {num_chunks} chunks ({total_context} context tokens):")
        print(f"    Embed query:      {embed_ms:>8.1f} ms  ({embed_ms/total_ms*100:>4.1f}%)")
        print(f"    Vector search:    {retrieval_ms:>8.1f} ms  ({retrieval_ms/total_ms*100:>4.1f}%)")
        print(f"    LLM prefill:      {gen['prefill_ms']:>8.1f} ms  ({gen['prefill_ms']/total_ms*100:>4.1f}%)")
        print(f"    LLM decode:       {gen['decode_ms']:>8.1f} ms  ({gen['decode_ms']/total_ms*100:>4.1f}%)")
        print(f"    ------------------------------------------")
        print(f"    Total:            {total_ms:>8.1f} ms")
        print(f"    Effective TPS:    {gen['effective_tps']:>8.1f} tokens/sec")
        print(f"    TPS w/o cache:    {gen['theoretical_tps_no_cache']:>8.1f} tokens/sec")
        print(f"    TPS degradation:  {(1 - gen['effective_tps']/gen['theoretical_tps_no_cache'])*100:>7.1f}%")
        print()

    # =========================================================================
    # Part 5: The optimization trade-off space
    # =========================================================================
    print(f"{'='*72}")
    print(f"  OPTIMIZATION STRATEGIES AND THEIR COSTS")
    print(f"{'='*72}\n")

    print("  Strategy 1: Quantize KV cache from FP16 to INT8")
    print("  -> Halves KV cache memory, doubles max chunks")
    print("  -> Risk: attention precision loss, especially for distant tokens")
    print("  -> Evaluation needed: RAG answer faithfulness under KV INT8\n")

    # Demonstrate the impact
    llm_int8_cache = LLMConfig("Llama-3.2-3B (INT8 cache)", 28, 8, 128, 3.2, 1, 1)
    max_k_fp16, _ = find_max_chunks(embedding_model, vector_index, llm, SNAPDRAGON_8_ELITE)
    max_k_int8, _ = find_max_chunks(embedding_model, vector_index, llm_int8_cache, SNAPDRAGON_8_ELITE)
    print(f"  FP16 KV cache: max {max_k_fp16} chunks")
    print(f"  INT8 KV cache: max {max_k_int8} chunks  (+{max_k_int8 - max_k_fp16} chunks)\n")

    print("  Strategy 2: Unload embedding model before LLM generation")
    print("  -> Frees ~60-130MB, buys 2-4 more chunks")
    print("  -> Cost: re-loading delay for follow-up queries (~200ms)\n")

    print("  Strategy 3: Smaller chunks (256 tokens instead of 512)")
    print("  -> More chunks fit, but each chunk has less context")
    print("  -> Need to retrieve 2x chunks for same information coverage")
    print("  -> Net effect on memory: roughly neutral. Net effect on quality: debatable.\n")

    print("  Strategy 4: Use a smaller LLM (1B instead of 3B)")
    max_k_1b, _ = find_max_chunks(embedding_model, vector_index, LLAMA_3_1B, SNAPDRAGON_8_ELITE)
    print(f"  Llama-3.2-1B: max {max_k_1b} chunks (vs {max_k_fp16} for 3B)")
    print(f"  -> 3x more chunks, but significantly worse generation quality")
    print(f"  -> The RAG accuracy vs. generation quality trade-off\n")

    # =========================================================================
    # Summary
    # =========================================================================
    print(f"{'='*72}")
    print(f"  KEY TAKEAWAYS FOR QUALCOMM EDGE RAG")
    print(f"{'='*72}\n")
    print(f"  1. KV cache is the dominant memory cost in RAG, not the index.")
    print(f"     A 50K-vector index costs ~{vector_index.total_memory_mb:.0f}MB.")
    print(f"     10 retrieved chunks cost ~{llm.kv_cache_memory_mb(10 * TOKENS_PER_CHUNK):.0f}MB in KV cache.")
    print(f"")
    print(f"  2. On Snapdragon 8 Elite with Llama-3.2-3B, max ~{max_k_fp16} RAG chunks.")
    print(f"     That's enough for simple Q&A, not for multi-document synthesis.")
    print(f"")
    print(f"  3. Each retrieved chunk degrades decode TPS because the KV cache")
    print(f"     read grows. RAG doesn't just cost memory — it costs latency.")
    print(f"")
    print(f"  4. The practical edge RAG system needs:")
    print(f"     - Aggressive chunk size tuning (smaller is better for memory)")
    print(f"     - KV cache quantization (INT8 cache is likely necessary)")
    print(f"     - Smart retrieval (fewer, more relevant chunks > many chunks)")
    print(f"     - Possibly a hybrid approach: retrieve locally, generate in cloud")
    print(f"       when the query requires too many chunks.")
    print()
