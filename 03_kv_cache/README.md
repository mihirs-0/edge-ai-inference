# Module 03: KV Cache — THE Binding Constraint for Edge LLM Inference

## Why KV Cache Is the Edge Constraint

In datacenter inference, the KV cache is a line item in a generous memory budget. On-device, it is frequently **the** factor that determines whether a model can run at all, and if so, at what context length.

Patterson and Hennessy (2024) identify long context and RAG as primary drivers of memory pressure for on-device inference. Their analysis shows that as models are asked to handle longer conversations, ingest retrieved documents, or maintain agentic tool-use transcripts, the KV cache — not the model weights — becomes the dominant memory consumer.

### The Core Formula

```
KV_cache_bytes = 2 * num_layers * num_kv_heads * head_dim * seq_len * precision_bytes * batch_size
```

Every factor except `seq_len` is fixed by the model architecture. **The KV cache grows linearly with context length** — and there is no way around this within standard attention. Double the context, double the cache.

### Why This Matters More on Edge Than Datacenter

| Resource | Datacenter (A100) | Flagship Phone (SD 8 Elite) | Ratio |
|----------|-------------------|----------------------------|-------|
| Total memory | 80 GB HBM | 16 GB LPDDR5X | 5x |
| Available for AI | ~70 GB | ~4-6 GB | 12-17x |
| Bandwidth | 2 TB/s | 77 GB/s | 26x |

A Llama-3-8B model with GQA-8 at 8K context needs ~256 MB of KV cache in FP16. That is a rounding error on an A100 (0.3% of memory) but represents 6% of the available memory on a phone — and that is **before** loading the model weights.

The arithmetic gets worse fast:
- At 16K context: ~512 MB KV cache
- At 32K context: ~1024 MB KV cache (1 GB for cache alone)
- With a 3B INT8 model (~3 GB weights): 3 GB weights + 1 GB cache + 0.2 GB overhead = 4.2 GB — **exceeds** the typical 4 GB AI budget

This is not a theoretical concern. It is the reason production edge LLMs are limited to 2K-4K context by default.

## The Scripts in This Module

### `01_kv_cache_memory_calc.py` — First Principles Computation

Computes KV cache size for real model architectures (Llama-3.2-1B/3B, Llama-3-8B, Phi-3-mini, Gemma-2B) across context lengths from 512 to 32K and multiple precision configurations. Produces fit/no-fit tables against a 4 GB device budget.

Key finding: Even the smallest model (Llama-3.2-1B) overflows at 32K context with FP16 cache. The max context is determined by the interplay of model size, KV head count, and quantization precision.

### `02_context_length_scaling.py` — The Memory Wall Visualized

Simulates the decode loop analytically, computing memory consumption, per-token latency, and throughput as context length increases. Generates plots showing the exact context length where each model hits the device memory wall.

Key finding: The "wall" is not gradual — performance is fine right up to the memory limit, then inference simply cannot continue. For bandwidth-bound decode, latency also increases linearly because the model must read the entire KV cache for every generated token.

### `03_kv_cache_compression.py` — Practical Compression Techniques

Implements and benchmarks five attention variants in a real (small) transformer:

1. **Multi-Head Attention (MHA)** — baseline, full KV cache
2. **Grouped-Query Attention (GQA)** — fewer KV heads shared across query groups
3. **Multi-Query Attention (MQA)** — single KV head, maximum compression
4. **Sliding Window Attention** — fixed memory regardless of context length
5. **Token Eviction** — keep first + last + highest-attention tokens

Key finding: GQA provides 2-4x cache reduction with minimal quality loss, which is why every major edge model uses it. Sliding window converts a linear memory problem into a constant one. Token eviction preserves long-range information that sliding window discards.

## Compression Techniques and Their Tradeoffs

### Grouped-Query Attention (GQA)
- **How it works**: Multiple query heads share a single KV head. Llama-3 uses 32 query heads with 8 KV heads (GQA-8), giving 4x KV cache reduction.
- **Quality impact**: Minimal — the K and V representations are more redundant across heads than Q representations.
- **Edge relevance**: This is the default choice. Every new edge model should use GQA.

### Multi-Query Attention (MQA)
- **How it works**: ALL query heads share a SINGLE KV head.
- **Quality impact**: Slightly more than GQA, especially on multi-hop reasoning tasks.
- **Edge relevance**: Used by Gemma. Provides maximum cache reduction when quality can tolerate it.

### Sliding Window Attention
- **How it works**: Each layer only attends to the most recent W tokens. The cache is a fixed-size ring buffer.
- **Quality impact**: Loses access to information beyond the window. Mitigated by information flow through layers (layer N's window covers different positions than layer N-1's effective receptive field).
- **Edge relevance**: Converts linear memory growth to constant. Used by Mistral.

### Token Eviction (H2O / StreamingLLM)
- **How it works**: Maintain a fixed-size cache by evicting tokens with the lowest cumulative attention scores. Always keep "attention sinks" (first tokens) and recent tokens.
- **Quality impact**: Task-dependent. Works well when attention is concentrated on few tokens (common). Degrades when the model needs uniform access to all context.
- **Edge relevance**: Best for agentic workloads where you want to preserve the system prompt and tool definitions while evicting old conversation turns.

### KV Cache Quantization
- **How it works**: Store the KV cache in INT8 instead of FP16, halving memory.
- **Quality impact**: Small if done carefully (per-channel quantization). Can be combined with any of the above techniques.
- **Edge relevance**: Free 2x improvement. Should always be used alongside GQA.

## Connection to RAG and Agentic Workloads

RAG and agentic workloads are the primary drivers of long context on edge. A typical agentic task might require:

| Context Component | Token Budget |
|---|---|
| System prompt + persona | 500 - 1,000 |
| Tool definitions (5-10 tools) | 500 - 2,000 |
| Conversation history | 1,000 - 5,000 |
| Retrieved RAG documents | 2,000 - 8,000 |
| Tool call/response pairs | 1,000 - 10,000 |
| **Total** | **5,000 - 26,000** |

At the upper end, this exceeds the maximum context length of most on-device configurations. This is the fundamental tension in edge AI: the most valuable use cases (agentic, RAG) demand the most context, but the hardware constrains context the most.

**The practical resolution**: Hybrid architectures where short, simple tasks run on-device (fast, private, offline) and complex, long-context tasks offload to cloud (capable but slower, requires connectivity). The KV cache budget is the decision boundary between these two paths.

## References

- Patterson, D. & Hennessy, J. (2024). Examining the limits of AI inference on mobile devices.
- Ainslie et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.
- Zhang et al. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.
- Xiao et al. (2023). Efficient Streaming Language Models with Attention Sinks.
