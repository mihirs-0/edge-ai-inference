# Module 00: Foundations — Why Edge Inference Is a Bandwidth Problem

## The Core Insight

Every optimization in edge AI inference traces back to a single constraint: **memory bandwidth**. Understanding *why* requires three conceptual building blocks, each demonstrated by a runnable script in this module.

---

## The Prefill / Decode Split

LLM inference is not one workload — it is two fundamentally different workloads stitched together:

**Prefill** processes the entire input prompt in a single forward pass. All tokens flow through the transformer in parallel, producing large matrix-matrix multiplications. This phase resembles training: the arithmetic intensity is high (hundreds of FLOPS per byte of weight data read), and the bottleneck is raw compute throughput (FLOPS).

**Decode** generates output tokens one at a time, autoregressively. Each step reads the *entire* weight matrix from DRAM but produces only a single output vector — a matrix-vector product. The arithmetic intensity collapses to roughly `2 / bytes_per_parameter` (about 1 FLOP/byte for FP16). The bottleneck shifts entirely to memory bandwidth.

As Patterson et al. write:
> "Prefill is similar to training — it is compute bound. Decode is inherently sequential, making it memory bound."

This split matters because most user-facing latency is determined by decode. A chatbot that prefills in 50ms but decodes at 3 tokens/sec *feels* slow. Optimizing prefill (the compute-bound phase) yields diminishing returns once decode (the bandwidth-bound phase) dominates the experience.

**Script:** `01_inference_anatomy.py` — Builds a minimal transformer from scratch, runs both phases with timing instrumentation, and prints arithmetic intensity for each to make the bottleneck difference concrete.

---

## The Memory Wall

The fundamental challenge is that compute capability has grown far faster than memory bandwidth:

| Era | GPU Compute | GPU Memory BW | Ratio |
|-----|-------------|---------------|-------|
| 2012 (Kepler)  | ~5 TFLOPS FP32   | ~200 GB/s (GDDR5)  | 25 FLOPS/byte |
| 2024 (Hopper)  | ~4000 TFLOPS FP8  | ~3350 GB/s (HBM3e) | 1194 FLOPS/byte |
| **Growth**      | **~800x**         | **~17x**            | **47x wider gap** |

On mobile the divergence is even starker:

| Era | NPU Compute | LPDDR BW | Ratio |
|-----|-------------|----------|-------|
| 2016 (early DSP) | ~1 TOPS INT8  | ~10 GB/s (LPDDR4)  | 100 ops/byte |
| 2024 (Snapdragon 8 Elite) | ~75 TOPS INT8 | ~50 GB/s (LPDDR5X) | 1500 ops/byte |
| **Growth** | **~75x** | **~5x** | **15x wider gap** |

The ridge point — the arithmetic intensity where a workload transitions from memory-bound to compute-bound — has moved dramatically to the right. More and more workloads fall into the memory-bound regime. LLM decode, with its arithmetic intensity of 1-4 FLOPS/byte, sits **hundreds to thousands of times** below the ridge on modern hardware.

This is the **memory wall**: adding more compute does not help when you cannot feed it fast enough.

---

## The Roofline Model

The roofline model is the analytical framework that makes all of this precise. It plots achievable performance (FLOPS/sec) against arithmetic intensity (FLOPS/byte):

```
Performance
(FLOPS/sec)
    |            ___________________  ← Peak Compute (flat ceiling)
    |           /
    |          /
    |         /   ← Bandwidth slope: perf = BW * AI
    |        /
    |       /
    |      /
    |     /
    |    /
    |___/__________________________ Arithmetic Intensity (FLOPS/byte)
         ^
     Ridge Point = Peak FLOPS / Peak BW
```

**Left of the ridge** (low arithmetic intensity): performance is limited by memory bandwidth. The only way to go faster is to either increase bandwidth or reduce data movement.

**Right of the ridge** (high arithmetic intensity): performance is limited by compute. Adding more FLOPS/sec helps here.

For LLM decode on edge hardware:
- Snapdragon 8 Elite ridge point: ~1,500 ops/byte
- LLM decode arithmetic intensity: ~1-4 ops/byte
- **Decode sits 375-1500x below the ridge**

This is why Patterson observes that *"high FLOPS on a giant die does not necessarily mean high performance"* for memory-bound workloads.

**Script:** `02_roofline_analysis.py` — Generates a roofline plot comparing datacenter GPU (H100), edge NPU (Snapdragon), and edge CPU (Cortex-X4), with prefill and decode workloads marked on each.

---

## The Bandwidth Ceiling on Decode

The roofline insight reduces to a single, brutal equation for decode throughput:

```
tokens/sec = memory_bandwidth / (num_parameters * bytes_per_parameter)
```

This is a **hard ceiling**. Some concrete numbers on Snapdragon 8 Elite (50 GB/s LPDDR5):

| Model | FP16 (2B/param) | INT8 (1B/param) | INT4 (0.5B/param) |
|-------|-----------------|-----------------|-------------------|
| 1B    | 25.0 tok/s      | 50.0 tok/s      | 100.0 tok/s       |
| 3B    | 8.3 tok/s       | 16.7 tok/s      | 33.3 tok/s        |
| 7B    | 3.6 tok/s       | 7.1 tok/s       | 14.3 tok/s        |
| 13B   | 1.9 tok/s       | 3.8 tok/s       | 7.7 tok/s         |

The 7B FP16 row tells the entire story: **3.6 tokens per second is not conversational**. That is roughly one word every half second. The same model at INT4 reaches 14.3 tok/s — usable for real-time interaction. The 4x improvement comes *entirely* from reading fewer bytes per parameter.

This is why quantization is not an optimization for edge deployment — it is a **requirement**.

**Script:** `03_memory_bandwidth_calc.py` — First-principles calculation of this ceiling across model sizes, precisions, and memory systems, with charts showing the quantization impact.

---

## Connecting to Strategy

Everything in this repository flows from the analysis in this module:

1. **Quantization** (Module 02) — Moving from FP16 to INT4 is the single highest-leverage optimization. It provides a direct 4x throughput improvement by halving, then halving again, the bytes read per parameter. Qualcomm's NPU INT4 support is not a nice-to-have; it is the architectural feature that makes 7B models viable on mobile.

2. **KV Cache Management** (Module 03) — The KV cache grows with sequence length and adds to the bytes read per decode step. Compressing or evicting cached states reduces bandwidth pressure and extends the usable context window.

3. **Operator Fusion** (Module 05) — Each unfused operation requires a round-trip to DRAM for intermediate results. Fusing adjacent operations keeps data in on-chip SRAM, effectively increasing bandwidth utilization.

4. **Model Architecture Choices** — Mixture-of-Experts (Module 07), speculative decoding, and other architectural innovations all share a common goal: extract more useful output per byte transferred from LPDDR.

**Qualcomm's NPU needs to extract maximum value from limited LPDDR bandwidth. Every architectural decision — quantization, KV cache management, operator fusion — is ultimately about moving along the roofline curve toward the ridge point, or equivalently, doing more useful work per byte read from memory.**

---

## Running the Scripts

Each script is independently runnable with no external dependencies beyond PyTorch, NumPy, and Matplotlib:

```bash
# From the repository root:
python 00_foundations/01_inference_anatomy.py   # Builds tiny transformer, times prefill vs decode
python 00_foundations/02_roofline_analysis.py   # Generates roofline plot (PNG)
python 00_foundations/03_memory_bandwidth_calc.py  # Bandwidth ceiling calculations + charts
```

All scripts use small/hand-coded models and run on laptop CPU in seconds.
