# 01_profiling: Edge AI Inference Profiling Framework

## Purpose

This module implements a **systematic profiling methodology** for understanding transformer model behavior on resource-constrained edge hardware. Every script is independently runnable and builds on a hand-coded GPT-2-style model (no HuggingFace dependency for the core model) to ensure we can reason about every operator in the trace.

The profiling workflow demonstrated here is the **same methodology** I used on AWS Trainium with the Neuron SDK, adapted for edge deployment targets like Qualcomm's Hexagon NPU (via QNN/SNPE).

## The Universal Profiling Loop

Regardless of hardware target, inference optimization follows the same loop:

```
instrument --> profile --> identify bottleneck --> optimize --> re-profile
```

On Trainium, I used `neuron-profile` to capture operator-level traces and discovered that certain attention patterns caused the Neuron compiler to generate suboptimal HLO. The same diagnostic approach applies to QNN -- the tools change, but the methodology is identical.

## Scripts

### 01_pytorch_profiler_basics.py
**What:** Profile a hand-built GPT-2 (4 layers, 256 hidden, 4 heads) using `torch.profiler`.

**Captures:**
- CPU time per operator (self-time and total time)
- Memory allocation per operator
- Operator ranking by wall-clock contribution
- Sequence length scaling analysis (reveals O(n^2) attention cost)

**Key insight:** The profiler table tells you WHERE time is spent. Without this, optimization is guesswork.

**Run:** `python 01_pytorch_profiler_basics.py`

---

### 02_memory_profiling.py
**What:** Track peak memory, allocation timeline, and memory breakdown across weights, activations, and KV cache.

**Captures:**
- Weight memory (static, can be quantized)
- Activation memory (dynamic, peaks during prefill)
- KV cache memory (grows with sequence length)
- Memory timeline across prefill and decode phases
- Scaling projections to real-world models (TinyLLaMA, LLaMA-7B, etc.)

**Key insight:** On edge devices with 12-16 GB shared LPDDR, we might have 4-6 GB available for AI. This profile tells us if we even fit. For a 7B model, INT4 quantization is not optional -- it's a hard requirement.

**Run:** `python 02_memory_profiling.py`

---

### 03_operator_breakdown.py
**What:** Profile and rank operators by time, then classify each for NPU compatibility.

**Captures:**
- Operator ranking (matmul, attention, layernorm, softmax, GELU, etc.)
- NPU compatibility classification (NATIVE / EMULATED / FALLBACK)
- Time-weighted NPU coverage score
- Operator category distribution (MatMul vs Attention vs Normalization vs Overhead)
- Optimization recommendations for edge deployment

**Key insight:** On Qualcomm's QNN/SNPE, not every PyTorch op has a direct NPU mapping. When an op falls back to CPU, you pay a data transfer penalty (NPU -> CPU -> NPU). This analysis catches fallback ops BEFORE you deploy to device.

**Run:** `python 03_operator_breakdown.py`

---

### 04_prefill_vs_decode_profiling.py
**What:** Profile prefill and decode phases SEPARATELY with KV cache support. Compute arithmetic intensity for each phase.

**Captures:**
- Prefill scaling with input length (super-linear due to O(n^2) attention)
- Decode per-token latency (roughly constant, bandwidth-bound)
- Arithmetic intensity comparison (FLOPs per byte accessed)
- Side-by-side prefill vs decode operator profiles

**Key insight:** Prefill is compute-bound (high arithmetic intensity), decode is memory-bandwidth-bound (low arithmetic intensity). This separation is critical for Qualcomm's benchmarking because prefill and decode may run on DIFFERENT hardware units.

**Run:** `python 04_prefill_vs_decode_profiling.py`

---

## How This Maps to Production Workflows

### Trainium / Neuron SDK (prior experience)
| This Module | Trainium Equivalent |
|---|---|
| `torch.profiler` | `neuron-profile` |
| Operator breakdown | HLO graph analysis |
| Memory profiling | HBM utilization tracking |
| NPU compatibility check | Neuron compiler op support matrix |
| Prefill vs decode split | NeuronCore utilization per phase |

On Trainium, I discovered that certain attention patterns caused the Neuron compiler to generate suboptimal HLO. The fix was to restructure attention computation to match patterns the compiler recognized. The same approach applies to QNN: understand what the compiler expects, and structure your model accordingly.

### Qualcomm QNN / Hexagon NPU (target)
| This Module | QNN Equivalent |
|---|---|
| `torch.profiler` | `qnn-profile` / Snapdragon Profiler |
| Operator breakdown | QNN IR operator analysis |
| Memory profiling | LPDDR bandwidth utilization |
| NPU compatibility check | QNN op support matrix / delegation analysis |
| Prefill vs decode split | NPU vs GPU scheduling decisions |

## Design Decisions

**Why hand-coded models?** So we control every layer and can reason about every operator in the profiler trace. HuggingFace models add layers of abstraction that obscure the actual computation.

**Why dataclasses everywhere?** They're self-documenting, type-safe, and give us structured output that can be consumed by downstream analysis scripts. Dictionaries lead to key-typo bugs.

**Why heavy comments?** Because profiling data without context is noise. Every measurement needs to be tied to a "so what?" -- what does this number mean for deployment?

**Why no CUDA/GPU code?** These scripts are designed to run on any machine (including laptops without GPUs). The profiling METHODOLOGY is hardware-agnostic; only the specific profiling tool changes when you move to device.

## Dependencies

- `torch` (PyTorch)
- `numpy` (for numerical utilities)
- Python standard library (`dataclasses`, `typing`, `time`, `math`)

No HuggingFace, no external model downloads, no GPU required.
