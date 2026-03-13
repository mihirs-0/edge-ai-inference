# 05 Edge-Specific Constraints: Same Physics, Different Universe

On-device LLM inference and datacenter LLM inference obey the same physics — memory bandwidth limits decode throughput, arithmetic intensity determines compute utilization, and quantization trades precision for speed. But the *constraints* are so dramatically different that edge inference is effectively a different engineering discipline.

This module explores the four constraints that define edge AI inference and make Qualcomm's benchmarking role critical.

## The Core Asymmetry

| Constraint | Datacenter (H100/B200) | Edge (Snapdragon 8 Gen 3) | Gap |
|---|---|---|---|
| Memory bandwidth | 3,350 GB/s (HBM3E) | 51.2 GB/s (LPDDR5) | **65x** |
| Available DRAM | 80-192 GB | 8-12 GB (usable) | **10-24x** |
| Sustained power | 700W (indefinite) | 5W (thermal-limited) | **140x** |
| Compute units | 1 (GPU) | 3 (CPU/GPU/NPU) | More complex |
| Cooling | Active (server fans) | Passive (phone case) | Fundamentally different |

These aren't small differences — they're order-of-magnitude gaps that change which optimizations matter and which metrics are meaningful.

## Scripts in This Module

### 01_bandwidth_bottleneck.py
**The single most important constraint.** During autoregressive decode, every token requires reading all model weights from memory. The theoretical maximum throughput is simply `bandwidth / model_size`. On LPDDR5, a 7B INT4 model has a ceiling of ~14 tok/s. On HBM3E, the same model can theoretically reach ~900 tok/s. The script computes comprehensive tables across model sizes (1B-13B), quantization levels (INT4/INT8/FP16), and memory technologies. It also analyzes bandwidth utilization efficiency — the gap between theoretical max and measured performance is *the* optimization target for Qualcomm's AI Engine team.

### 02_thermal_throttling_sim.py
**The constraint that datacenter engineers never think about.** A Snapdragon 8 Gen 3 can burst to ~15W for a few seconds, but must throttle to ~5W sustained to avoid overheating. This means benchmarks that only measure burst performance are misleading — a "50 tok/s burst" that degrades to "8 tok/s sustained" after 10 seconds is not a 50 tok/s device. The script simulates a 60-second inference session under four thermal scenarios (cold start, warm device, hot pocket, active cooling) and generates plots showing throughput degradation over time. It quantifies how much burst-only benchmarks overstate real-world performance.

### 03_heterogeneous_scheduling.py
**The complexity unique to mobile SoCs.** A datacenter GPU is one massive compute unit. A mobile SoC has three (CPU/GPU/NPU), each with different strengths: NPU is 10-50x faster for quantized matmul, but CPU handles irregular ops better. The naive approach — always pick the fastest unit per operator — fails because data transfer between units has non-trivial cost (DMA setup, cache invalidation, format conversion). The script simulates scheduling a transformer layer across CPU/GPU/NPU with realistic transfer costs and demonstrates a counter-intuitive result: sometimes running everything on NPU (even suboptimal ops) beats a mixed schedule because it avoids transfer overhead.

### 04_model_tiering.py
**Running models too big for DRAM.** Inspired by David Patterson's HBF (Hot/Big/Fast) proposal for datacenter memory hierarchies, this script explores flash-tiered inference on mobile. Phones already have a natural two-tier hierarchy: LPDDR5 DRAM (fast, 8-12 GB) and UFS flash (slower, 256-512 GB). By pipelining flash reads with NPU computation (prefetching layer N+1 while computing layer N), the flash latency can be partially or fully hidden. The script calculates when this becomes viable — a 13B model becomes usable with UFS 4.0, and UFS 5.0 could enable 30B+ models on-device.

## Why These Constraints Make the Benchmarking Role Critical

On a datacenter GPU, benchmarking is relatively straightforward: measure throughput, latency, and memory usage under steady-state conditions. The hardware runs at rated power indefinitely, there's one compute unit, and models always fit in memory.

On mobile, benchmarking requires measuring across a multi-dimensional space:

1. **Bandwidth utilization** — Not just tok/s, but tok/s as a percentage of theoretical maximum. This reveals whether the bottleneck is hardware or software.

2. **Sustained vs. burst performance** — A benchmark must run long enough to hit thermal throttling (30-60 seconds minimum). Reporting only burst numbers is actively misleading.

3. **Thermal-aware metrics** — Same model, same device, different thermal starting conditions = different results. Benchmarks must control for and report thermal state.

4. **Cross-unit scheduling efficiency** — When operators split across CPU/GPU/NPU, the benchmark must measure transfer overhead separately from compute time to identify scheduling inefficiencies.

5. **Memory tiering impact** — For models that don't fit in DRAM, benchmarks must distinguish between pipeline-steady-state performance and cold-start loading latency.

6. **Energy efficiency (tok/J)** — On mobile, power consumed = battery drained = heat generated = thermal throttling. Speed without efficiency is self-defeating.

Each of these dimensions adds complexity that doesn't exist in datacenter benchmarking. This is why Qualcomm needs dedicated benchmarking infrastructure — and why this role requires understanding the physics of edge inference, not just software engineering.

## Running

```bash
# Each script is independently runnable with no external dependencies
python 01_bandwidth_bottleneck.py
python 02_thermal_throttling_sim.py   # Generates thermal_throttling_curves.png
python 03_heterogeneous_scheduling.py
python 04_model_tiering.py
```
