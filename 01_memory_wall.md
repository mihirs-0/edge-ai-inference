# Memo 1: The Memory Wall and What It Means for Evaluation

## The Problem in One Sentence

On-device LLM inference is not compute-limited — it's memory-limited. Most evaluation frameworks measure the wrong bottleneck.

## Why Memory, Not Compute?

Inference has two phases. **Prefill** processes the entire input prompt at once — it's parallel and compute-bound, similar to training. **Decode** generates tokens one at a time — it's sequential and memory-bound, because each token generation requires reading the model weights and the entire KV-cache from memory, but performs very little arithmetic per byte read.

The ratio of computation to memory access is called **arithmetic intensity** (FLOPs per byte). Training and prefill have high arithmetic intensity. Decode has extremely low arithmetic intensity — often below 1 FLOP/byte for large models. This means the processor spends most of its time waiting for data to arrive from memory, not computing.

On a phone, this problem is worse than in a data center:

| | Data Center (H100) | Mobile (Snapdragon 8 Elite) |
|---|---|---|
| Memory bandwidth | ~3.35 TB/s (HBM3) | ~70 GB/s (LPDDR5X) |
| Compute (INT8) | ~2000 TOPS | ~45 TOPS |
| Bandwidth/Compute ratio | ~1.6 bytes/OP | ~1.5 bytes/OP |
| Total memory | 80 GB HBM | ~12-16 GB shared LPDDR |

The bandwidth-to-compute ratios are actually similar, but the absolute bandwidth on mobile is ~50x lower. And crucially, the memory is **shared** with the operating system, apps, camera buffer, and everything else. A 7B model in INT8 takes ~7GB — that's half the phone's total RAM before you even start inference.

## What This Means for Evaluation

If your evaluation framework only tracks accuracy and total latency, you're missing the mechanism. Two models can have identical accuracy and identical total latency but be bottlenecked by completely different things — and require completely different optimizations.

**What I'd measure for an edge inference evaluation framework:**

1. **Latency decomposition.** Separate prefill latency from decode latency. Report both. A model that prefills in 100ms but decodes at 15 tokens/sec has a very different optimization path than one that prefills in 400ms but decodes at 40 tokens/sec.

2. **Arithmetic intensity per phase.** Measure actual FLOPs and actual bytes moved. Plot on a roofline model. This tells you whether you're compute-bound or memory-bound, and by how much. If you're 4x below the roofline, no amount of compute optimization will help — you need to reduce memory traffic.

3. **Memory high-water mark over time.** Don't just measure peak memory. Track memory usage across the entire inference timeline. The KV-cache grows with each generated token. There's a sequence length at which the cache pushes total memory past the device budget. Finding that crossover point is critical for defining the model's maximum context length on a given device.

4. **Bandwidth utilization.** What fraction of theoretical memory bandwidth is the model actually using? Gaps indicate inefficiency in the memory access pattern — padding, fragmentation, or suboptimal data layout.

## Connection to My Work

In my inference profiling project, I decomposed LLM inference into prefill and decode stages and measured where latency comes from. The key finding was a ~2x gap between theoretical compute-bound throughput and actual throughput at longer sequences — the signature of a memory-bound regime. The crossover from compute-bound to memory-bound happened at a specific sequence length that depended on model size and KV-cache configuration.

This diagnostic approach — decompose, measure per-component, identify the bound, find the crossover — is exactly what an edge inference evaluation framework needs. The specific hardware changes (LPDDR instead of HBM, Hexagon HTP instead of CUDA cores), but the methodology transfers.

## Open Questions

- **KV-cache quantization evaluation.** If you quantize the KV-cache from FP16 to INT8 to save memory, how do you measure the quality impact? Perplexity might not change much, but attention pattern fidelity — which heads attend to which tokens — could shift in ways that affect specific task types. Do we need attention-pattern-aware evaluation metrics?

- **Memory pressure under real workloads.** Benchmarks typically run inference in isolation. On a real phone, the OS reclaims memory unpredictably. How does inference quality degrade under memory pressure? Does the runtime handle OOM gracefully, or does it crash? This is an evaluation gap.

- **The flash memory opportunity.** Patterson and Ma (2025) propose High Bandwidth Flash (HBF) for data center inference — stacking flash dies like HBM for 10x capacity. A constrained version of this idea could apply to mobile: use the phone's flash storage to hold model weights that don't fit in DRAM, with an intelligent paging strategy. Evaluating the latency penalty of flash-backed weight loading versus the capability gain of larger models is an open benchmarking problem.
