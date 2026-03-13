# Edge vs Datacenter: Systematic Comparison

A detailed comparison of datacenter GPU inference (NVIDIA H100) and edge inference (Qualcomm Snapdragon 8 Elite) to establish the benchmarking context for on-device AI.

---

## Comparison Table

| Dimension | Datacenter (H100 SXM) | Edge (Snapdragon 8 Elite) | Ratio (DC:Edge) |
|-----------|----------------------|---------------------------|------------------|
| Memory type | HBM3E | LPDDR5X | -- |
| Memory bandwidth | 3,350 GB/s | ~51 GB/s | ~66:1 |
| Memory capacity (AI-available) | 80 GB dedicated | ~6 GB usable (shared) | ~13:1 |
| Peak compute | 3,958 TFLOPS (FP8) | 75 TOPS (INT8) | ~53:1 |
| Power envelope | 700W sustained | ~5W sustained (full SoC) | 140:1 |
| Typical batch size | 64-256 | 1 (single user) | 64-256:1 |
| KV cache budget | 40+ GB | 2-3 GB | ~16:1 |
| Max model size (INT4) | 300B+ parameters | 7-13B parameters | ~30:1 |
| Primary bottleneck | Memory bandwidth | Memory bandwidth (worse) | -- |
| Cost per unit | ~$30,000-40,000 | ~$150-200 (SoC only) | ~200:1 |
| Units deployed | Millions | Billions (smartphones) | 1:1000 |

---

## Dimension-by-Dimension Analysis

### Memory Type: HBM3E vs LPDDR5X

**Why they differ**: HBM (High Bandwidth Memory) was designed specifically for high-performance computing. It stacks multiple DRAM dies vertically and connects them via thousands of through-silicon vias (TSVs), creating a very wide data bus (1024-bit per stack). LPDDR5X was designed for mobile devices, optimizing for power efficiency and physical footprint rather than raw bandwidth. It uses a conventional planar architecture with a narrower bus.

**What it means for benchmarking**: The memory technologies have fundamentally different characteristics. HBM excels at sustained sequential bandwidth. LPDDR5X is optimized for burst access patterns typical of mobile workloads (display refresh, app loading). LLM inference demands sustained sequential bandwidth -- the exact pattern LPDDR was NOT optimized for. Benchmarking must measure sustained (not burst) bandwidth utilization.

### Memory Bandwidth: 3,350 GB/s vs ~51 GB/s

**Why they differ**: HBM3E achieves its bandwidth through extreme parallelism: multiple stacks, each with a 1024-bit interface, running at high frequency. The H100 has 5 HBM3E stacks. LPDDR5X uses a 4x16-bit channel architecture (64 bits total per package) at ~8.5 Gbps per pin, yielding roughly 51 GB/s in a typical smartphone configuration.

**What it means for benchmarking**: This 66:1 ratio is the single most important number for understanding edge AI limitations. For a memory-bound workload like LLM decode:

- H100: 70B model (INT4, ~35 GB) → 35 GB / 3,350 GB/s = ~10.4 ms/token → ~96 tokens/sec (theoretical max, batch 1)
- Snapdragon: 7B model (INT4, ~3.5 GB) → 3.5 GB / 51 GB/s = ~69 ms/token → ~14.5 tokens/sec (theoretical max)

The edge device runs a 10x smaller model and still generates tokens 6.6x slower. This is the memory bandwidth wall in practice. Benchmarking must report achieved bandwidth as a fraction of theoretical peak to identify optimization headroom.

### Memory Capacity: 80 GB vs ~6 GB Usable

**Why they differ**: The H100's 80 GB HBM is dedicated entirely to the GPU. No other process competes for it. On a smartphone, the total LPDDR might be 12-16 GB, but the OS, display compositor, background apps, and system services consume 6-10 GB. The AI workload gets whatever is left -- typically 4-6 GB, and this can change dynamically as other apps launch or the OS reclaims memory.

**What it means for benchmarking**: Memory capacity determines the maximum model size and context length. With 6 GB available:

- Model weights (INT4): A 7B model requires ~3.5 GB; a 13B model requires ~6.5 GB (does not fit)
- KV cache: For a 7B model with 3.5 GB for weights, only ~2-2.5 GB remains for KV cache
- Context length is directly limited by KV cache capacity

Benchmarking must measure under realistic memory pressure, not with a freshly booted device with maximum available memory. Must also test memory allocation failure scenarios and graceful degradation.

### Compute: 3,958 TFLOPS vs 75 TOPS

**Why they differ**: The H100 has thousands of CUDA cores, hundreds of Tensor Cores, and runs at high clock speeds with 700W of power. The Snapdragon 8 Elite's Hexagon HTP is a specialized tensor accelerator designed for power efficiency, not raw throughput. The H100 also supports FP8 natively, while the Snapdragon primarily targets INT8 and INT4.

**What it means for benchmarking**: The 53:1 compute ratio is actually less important than it appears. Since LLM decode is memory-bound on BOTH platforms, the compute disparity matters primarily during prefill (prompt processing). For decode, both platforms are bottlenecked by memory bandwidth, not compute. Benchmarking should verify this by checking compute utilization during decode -- it should be low on both platforms. If it is high on edge, something is wrong (likely an inefficient implementation doing unnecessary computation).

The precision difference matters: INT8/INT4 quantization on edge introduces quality degradation that FP8 on datacenter does not. Benchmarking must pair performance metrics with quality metrics (perplexity, task accuracy).

### Power: 700W vs 5W

**Why they differ**: The H100 is a 814 mm^2 die fabricated on TSMC 4N with no power constraints beyond datacenter cooling capacity. The Snapdragon 8 Elite must operate within a smartphone's thermal envelope -- the device has no fan, limited heat dissipation surface area, and battery life requirements. The 5W figure is generous; sustained AI inference typically must stay at 3-4W to avoid thermal throttling.

**What it means for benchmarking**: Power changes EVERYTHING about how you benchmark:

- **Thermal throttling**: Edge benchmarks must run for minutes, not seconds. Initial performance degrades as the device heats up. A 10-second benchmark is misleading.
- **TOPS/watt**: H100 delivers ~5.7 TFLOPS/W (FP8). Snapdragon delivers ~15 TOPS/W (INT8). Edge is actually more power-efficient per operation, but has far fewer total operations available.
- **Battery impact**: An inference workload consuming 5W drains a 5000 mAh / 3.7V (~18.5 Wh) battery in 3.7 hours. Users will not accept this for continuous use. Benchmarking must include power measurement, not just performance.
- **Sustained vs burst**: Report sustained performance (after thermal equilibrium), not peak burst performance.

### Batch Size: 64-256 vs 1

**Why they differ**: A datacenter GPU serves many concurrent users. Batching multiple requests together amortizes the cost of loading model weights from memory -- you load weights once and multiply against multiple input vectors. On a smartphone, there is one user making one request at a time. There is no batching opportunity.

**What it means for benchmarking**: Batch size 1 is the worst case for hardware utilization. It means:

- Every byte of model weights loaded from memory produces the minimum possible output (one token for one user)
- The compute-to-memory ratio is at its worst
- Datacenter GPUs handle this by batching; edge cannot
- Continuous batching and other datacenter serving optimizations are irrelevant on edge
- Benchmark with batch size 1 ONLY for edge; any other batch size is not representative

This also means direct TOPS comparisons between datacenter and edge are misleading. The H100's effective throughput scales with batch size; the Snapdragon's does not.

### KV Cache Budget: 40+ GB vs 2-3 GB

**Why they differ**: KV cache stores the key and value tensors for all previous tokens, enabling the model to attend to context without recomputation. The budget is determined by available memory after model weights are loaded. With 80 GB total and (say) 35 GB for a 70B INT4 model, the H100 has 45 GB for KV cache. With 6 GB total and 3.5 GB for a 7B INT4 model, the Snapdragon has ~2-2.5 GB.

**What it means for benchmarking**: KV cache budget directly determines maximum context length. For a 7B model with GQA (grouped query attention):

- Each token's KV cache entry might be ~0.5-1 MB (depends on architecture)
- 2 GB budget → ~2,000-4,000 tokens of context
- This is far below the 128K+ context windows advertised for cloud models

Benchmarking must report context length limits and measure performance degradation as context grows. Must also evaluate KV cache compression techniques (quantized KV cache, sliding window, etc.) and their quality impact.

### Max Model Size: 300B+ vs 7-13B

**Why they differ**: Pure arithmetic from memory capacity. An INT4 model requires approximately 0.5 GB per billion parameters. With 80 GB, you can fit 160B (with room for KV cache, even larger with offloading). With 6 GB usable, you can fit roughly 7B comfortably or 13B with aggressive memory management and minimal KV cache.

**What it means for benchmarking**: Model size correlates (imperfectly) with quality. The gap between a 7B model and a 70B model on standard benchmarks (MMLU, HumanEval, etc.) is significant. Edge AI must close this gap through:

- Better small model architectures (Gemma, Phi, Qwen at 7B class)
- Quantization-aware training to preserve quality at INT4
- Task-specific fine-tuning to match larger model quality on narrow tasks
- Distillation from larger teacher models

Benchmarking must measure both raw performance (tokens/sec, latency) AND quality (accuracy on relevant benchmarks) to give a complete picture. A model that runs fast but gives poor answers is not useful.

### Primary Bottleneck: Memory Bandwidth (Both)

**Why they are the same**: Both platforms are memory-bandwidth-bound during LLM decode because the fundamental operation is the same: load model weights, multiply by a single input vector, produce one output token. The arithmetic intensity of this operation is extremely low regardless of the hardware.

**What it means for benchmarking**: This shared bottleneck means the same optimization strategies matter on both platforms:

- Quantization (reduce bytes loaded per parameter)
- Weight pruning (skip zero weights, load fewer bytes)
- Speculative decoding (generate multiple tokens per weight load)
- KV cache compression (reduce memory traffic for attention)
- Operator fusion (reduce intermediate memory reads/writes)

The benchmarking methodology transfers between platforms. A Qualcomm benchmarking engineer can apply the same analytical framework used for datacenter inference, adapted for edge constraints.

---

## The Efficiency Frontier

Despite being "worse" on every absolute metric, edge devices occupy a different and important position on the efficiency frontier:

| Efficiency Metric | H100 | Snapdragon 8 Elite | Winner |
|-------------------|------|---------------------|--------|
| TOPS/watt | ~5.7 | ~15 | Edge |
| Tokens/dollar (hardware) | Lower (high capex) | Higher (device already purchased) | Edge |
| Tokens/dollar (operating) | Depends on utilization | Free (no marginal cost to user) | Edge |
| Latency (no network) | +20-100ms network RTT | 0ms network overhead | Edge |
| Privacy | Data leaves device | Data stays on device | Edge |
| Availability | Requires connectivity | Works offline | Edge |

Edge inference is not trying to match datacenter performance. It is trying to deliver acceptable quality at a radically different operating point -- one where power efficiency, cost, latency, and privacy matter more than peak throughput.

---

## Implications for Benchmarking Methodology

Given this analysis, an edge AI benchmarking methodology must:

1. **Always report in context**: Never present edge numbers without the datacenter comparison context. Stakeholders need to understand what "good" means for edge.

2. **Use edge-realistic conditions**: Batch size 1, sustained (not burst) measurements, realistic memory availability, thermal equilibrium.

3. **Pair performance with quality**: Tokens/sec is meaningless without accuracy. A fast model that gives wrong answers is worse than a slow model that gives right answers.

4. **Measure power**: Tokens/watt is the edge differentiator. Must use actual power measurement (Monsoon power monitor or equivalent), not estimates.

5. **Test at multiple model sizes**: 1B, 3B, 7B -- show the performance-quality tradeoff curve, not a single point.

6. **Include loading and initialization time**: On edge, model loading from flash to DRAM is a significant cost that datacenter benchmarks ignore (models stay resident in HBM).

7. **Measure under memory pressure**: Test with background apps consuming memory. Report behavior when the OS reclaims memory mid-inference.

---

*These notes represent synthesized analysis for interview preparation, not primary research.*
