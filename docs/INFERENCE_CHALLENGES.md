# Inference Challenges: The Memory Wall in LLM Serving

Reference notes synthesizing Patterson & Ma, "The Imminent Plateau of LLM Inference" (Google, 2025), and related work on memory-bound inference.

---

## The Two Phases of Autoregressive Inference

LLM inference is not a single operation. It decomposes into two fundamentally different computational phases:

### Prefill (Prompt Processing)

- Processes the entire input prompt in parallel
- All input tokens are known, enabling batched matrix multiplications
- **Compute-bound**: utilizes GPU/accelerator ALUs efficiently
- Arithmetic intensity is high (many FLOPs per byte loaded)
- Analogous to a training forward pass over a fixed sequence
- Time scales with prompt length but benefits from parallelism

### Decode (Token Generation)

- Generates output tokens one at a time, autoregressively
- Each new token depends on the previous token (sequential dependency)
- **Memory-bound**: must load entire model weights for each token generated
- Arithmetic intensity is extremely low (very few FLOPs per byte loaded)
- The accelerator's compute units sit mostly idle, waiting for memory
- Time scales with output length and is fundamentally sequential

The key insight from Patterson & Ma: most real-world LLM serving is dominated by the decode phase, yet most AI hardware was designed to maximize compute throughput (FLOPS), not memory bandwidth. This is the fundamental mismatch.

---

## The Memory Wall: Quantified

### The Divergence (2012-2022)

| Metric | Growth Factor | Annualized |
|--------|--------------|------------|
| GPU peak FP64 FLOPS | ~80x | ~55% CAGR |
| GPU memory bandwidth | ~17x | ~33% CAGR |
| Gap (compute/bandwidth ratio) | ~4.7x | Widening |

Compute capability has grown nearly 5x faster than the ability to feed data to the compute units. This means that for memory-bound workloads (like LLM decode), the hardware is becoming proportionally LESS efficient over time, not more. Each new GPU generation adds FLOPS that cannot be utilized during decode because the memory system cannot supply data fast enough.

### What This Means Concretely

For a 70B parameter model in FP16 (140 GB):
- To generate one token, you must read all 140 GB of weights from memory
- On an H100 with 3.35 TB/s bandwidth: 140 GB / 3.35 TB/s = ~42 ms per token (theoretical minimum)
- The H100 has 3,958 TFLOPS FP8, but during decode, most of this sits idle
- You are paying for (and powering) compute you cannot use

The memory wall is not a future concern. It is the present reality of LLM inference economics.

---

## HBM Cost Trends: Moving the Wrong Direction

This is one of the most important findings in the Patterson/Ma analysis.

### HBM: Costs Rising

| Metric | Trend | Cause |
|--------|-------|-------|
| $/GB (HBM) | Increasing | Complex manufacturing, TSV stacking, low yields, demand exceeding supply |
| $/GB/s (HBM bandwidth) | Increasing | Each HBM generation adds bandwidth but at rising cost per unit |
| HBM share of GPU BOM | Increasing | HBM3E is a larger fraction of total chip cost than HBM2 was |

### DDR/LPDDR: Costs Historically Decreasing

| Metric | Trend | Cause |
|--------|-------|-------|
| $/GB (DDR5/LPDDR5) | Historically decreasing, now volatile | Mature manufacturing, but HBM cannibalizing supply |
| $/GB/s (DDR bandwidth) | Decreasing | Incremental improvements in signaling |

The divergence is structural: HBM is getting more expensive per unit of bandwidth even as DDR historically got cheaper. This means the brute-force solution (just add more HBM) has diminishing economic returns. It is the wrong curve to ride.

**Edge implication**: Edge devices use LPDDR, not HBM. LPDDR bandwidth is roughly 67x lower than HBM3E (50 GB/s vs 3,350 GB/s). The memory wall on edge is not just a wall -- it is a cliff. But LPDDR is also far cheaper per GB, and the cost trajectory (absent HBM cannibalization effects) is more favorable. Edge inference must be designed around extreme memory constraints, not against them.

---

## Four Research Directions

Patterson & Ma identify four promising directions to address the memory wall:

### 1. High Bandwidth Flash (HBF)

- Use NAND flash as a secondary memory tier for model weights
- Flash is 10-100x cheaper per GB than DRAM, with 10-100x more capacity
- Flash bandwidth is low (~10-20 GB/s for NVMe) but improving
- Research direction: use DRAM as a cache for hot weights, flash for cold weights
- Particularly relevant for MoE models where only a fraction of experts are active

**Edge relevance**: Smartphones already have 128-512 GB of NAND flash. If flash-based weight loading can be made viable, it would dramatically expand the model sizes deployable on edge devices. The latency penalty might be acceptable for some use cases.

### 2. Processing-Near-Memory (PNM) / Processing-In-Memory (PIM)

- Move compute closer to where data lives, rather than moving data to compute
- Reduce the distance (and energy) of data movement
- Examples: Samsung's HBM-PIM, UPMEM PIM-DIMM
- Challenges: limited compute capability at memory, programming model complexity

**Edge relevance**: Qualcomm's Hexagon HTP already embodies some PNM principles by tightly coupling tensor compute with local memory. Further integration could improve edge inference efficiency.

### 3. 3D Stacking and Advanced Packaging

- Stack memory directly on top of or adjacent to compute dies
- Reduces interconnect distance, increases bandwidth per watt
- Examples: HBM itself is 3D stacked DRAM; future work involves logic-on-memory stacking
- Challenges: thermal management, yield, cost

**Edge relevance**: Mobile SoCs already use advanced packaging (package-on-package for LPDDR). Future SoCs could integrate tighter memory-compute coupling specifically for AI workloads.

### 4. Low-Latency Interconnect

- Faster connections between compute nodes for distributed inference
- Relevant for disaggregated memory architectures
- Technologies: CXL (Compute Express Link), UCIe, NVLink
- Enables memory pooling across devices

**Edge relevance**: Less directly applicable to single-device edge inference, but relevant for edge server / multi-device scenarios.

---

## Which Trends Stress Which Resources

| Trend | Stresses Compute | Stresses Memory BW | Stresses Memory Capacity |
|-------|-------------------|---------------------|--------------------------|
| Larger models | Moderate | High | High |
| Longer contexts | High (prefill) | High (KV cache) | High (KV cache) |
| Higher quality (less quantization) | Low | High | High |
| Larger batch sizes | High | Moderate (amortized) | High |
| MoE architectures | Low (sparse) | Extreme | Extreme |
| Multimodal inputs | High (vision encoder) | Moderate | Moderate |
| Speculative decoding | High (draft model) | Moderate | Moderate |

The dominant trend is clear: nearly everything stresses memory bandwidth and capacity. Compute is rarely the bottleneck for inference.

---

## The Core Insight

> "The current AI hardware philosophy is a mismatch to LLM Decode inference."

AI accelerators have been designed around a training-centric worldview: maximize FLOPS, because training is compute-bound. But the world is shifting from training to inference. Inference revenue will exceed training spend. And inference (specifically decode) is memory-bound.

The industry is building hammers when the problem requires screwdrivers.

This mismatch is an opportunity for architectures that prioritize memory bandwidth and efficiency over raw FLOPS. Qualcomm's Hexagon HTP, while far less powerful than an H100 in absolute terms, is designed for efficient memory access patterns. The question is whether it can be optimized well enough to run meaningful models at acceptable latency.

---

## Why This Matters MORE on Edge

Edge devices face every challenge in the Patterson/Ma analysis, but amplified:

| Challenge | Datacenter Mitigation | Edge Reality |
|-----------|-----------------------|-------------|
| Memory bandwidth wall | HBM3E at 3.35 TB/s | LPDDR5 at ~50 GB/s (67x worse) |
| Memory capacity | 80 GB dedicated HBM | 6 GB available of shared LPDDR (13x worse) |
| Batch size amortization | Batch 64-256 to amortize weight loads | Batch size 1, always (no amortization) |
| KV cache budget | 40+ GB available | 2-3 GB maximum |
| Power for memory access | 700W budget | 5W total SoC budget |
| Multiple memory tiers | HBM + DDR + SSD | LPDDR + NAND flash (larger gap) |

The memory wall is the defining constraint of edge AI. Every optimization technique -- quantization, pruning, KV cache compression, speculative decoding, MoE routing -- is ultimately an attempt to work around the fact that edge devices cannot move data fast enough.

---

## MoE Exacerbating the Memory Problem

Mixture-of-Experts (MoE) models (e.g., Mixtral, DBRX, likely GPT-4) use sparse activation: only a subset of experts process each token. This reduces compute requirements but makes the memory problem worse:

- **Total parameter count is huge** (Mixtral 8x7B has ~47B total parameters)
- **Active parameters per token are small** (Mixtral uses 2 of 8 experts, ~13B active)
- **But all expert weights must be resident in memory** (or swapped in with latency penalty)
- **Memory access patterns become irregular** (different experts activated for different tokens)
- **Prefetching is hard** (cannot predict which experts will be needed)

On edge devices, MoE is particularly challenging:
- Cannot fit all experts in LPDDR simultaneously for large models
- Swapping experts from flash to DRAM introduces unacceptable latency
- The memory bandwidth is too low to load experts on-demand at interactive speeds
- Small MoE models (where all experts fit in memory) may lose the quality advantage

This is an active research area. Efficient expert caching and prediction could make MoE viable on edge, but it remains an open problem.

---

## Implications for Benchmarking

For a benchmarking engineer at Qualcomm, the Patterson/Ma analysis implies:

1. **Measure memory bandwidth utilization, not FLOPS utilization** -- FLOPS utilization will always be low for decode; this is expected, not a bug
2. **Separate prefill and decode metrics** -- they have completely different characteristics and bottlenecks
3. **Report tokens/second AND tokens/second/watt** -- power efficiency is the edge differentiator
4. **Measure at batch size 1** -- this is the realistic edge scenario; batch size > 1 numbers are misleading for mobile
5. **Track memory bandwidth achieved vs theoretical** -- the gap between peak and achieved bandwidth reveals optimization opportunities
6. **Profile KV cache memory usage** -- this is often the binding constraint on context length, not model size
7. **Test with realistic prompt/completion ratios** -- the prefill/decode mix affects overall performance

---

## Sources

- Patterson, D. & Ma, Y. "The Imminent Plateau of LLM Inference." Google, 2025.
- Related: Gholami et al., "AI and Memory Wall." arXiv, 2024.
- HBM pricing data from industry analyst reports (TrendForce, Yole)

*These notes represent synthesized analysis for interview preparation, not primary research.*
