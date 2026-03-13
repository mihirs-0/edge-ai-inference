# Module 02: Quantization -- The Primary Optimization Lever for Edge

## Why This Module Exists

Quantization is the single most impactful technique for fitting LLMs onto edge devices. On a Snapdragon 8 Elite with ~6 GB available for inference, a 7B model at FP32 requires 28 GB -- 4.7x over budget. At INT4, it fits in 3.5 GB with room for KV cache and runtime overhead.

But quantization is lossy compression. The question is never "does it lose information?" -- it always does. The question is: **where does it break, and how do you detect the break before it reaches the user?**

## The Numerics Shift: Why It Matters Now

Each hardware generation targets different numeric formats:

| Generation | GPU/NPU | Primary Format | Why |
|-----------|---------|---------------|-----|
| A100 | NVIDIA | FP16/BF16 | Training and inference at 16-bit |
| H100 | NVIDIA | FP8 | 2x throughput vs FP16 for inference |
| Rubin (upcoming) | NVIDIA | FP4/FP6 | Pushing the precision frontier lower |
| Snapdragon 8 Elite | Qualcomm HTP | INT8/INT4 | Edge-optimized integer arithmetic |
| Snapdragon X Elite | Qualcomm HTP | INT8/INT4 | PC-class NPU with same precision targets |

The trend is clear: precision is dropping with every generation. Each step down halves memory and roughly doubles throughput -- but only if quality survives the compression. **Evaluation is the gatekeeper**: it determines whether a model at a given precision ships or gets blocked.

On Snapdragon, the Hexagon Tensor Processor (HTP) is optimized for INT8 and INT4 arithmetic. FP16 runs on the GPU. The choice between HTP (integer, fast, power-efficient) and GPU (floating-point, flexible, power-hungry) is a precision-driven deployment decision that evaluation data informs.

## The Three Failure Modes (from Memo 2)

Quantization doesn't fail in one way -- it fails in three distinct ways, each requiring different detection strategies:

### Failure Mode 1: The Uniform Drop

**What happens:** Accuracy drops uniformly across all tasks by 1-2%. Perplexity increases slightly.

**Detection:** Standard benchmarks catch this. Perplexity, task accuracy, F1 -- any aggregate metric shows the drop.

**Why it's boring:** This is the expected cost of quantization. It's usually acceptable and doesn't require special evaluation.

### Failure Mode 2: The Selective Collapse

**What happens:** Overall accuracy drops only 1%, but a specific capability collapses -- math reasoning drops 15%, or code generation produces invalid syntax 3x more often.

**Detection:** This is where standard evaluation **fails**. You need task-stratified evaluation: break your test suite into capability categories and report per-category metrics. A 1% aggregate drop that hides a 15% math drop is a shipping-blocking bug that a single perplexity number will never catch.

**Why it's dangerous:** The OEM ships the model, users start complaining about math being broken, and the aggregate benchmarks said everything was fine.

**Mitigation:** Per-layer sensitivity analysis (Script 03) identifies which layers encode which capabilities. Mixed precision keeps sensitive layers at higher precision.

### Failure Mode 3: The Distribution Shift

**What happens:** Output distribution subtly shifts. The model becomes more repetitive, favors shorter responses, loses rare tokens. It "sounds" different even though accuracy benchmarks look fine.

**Detection:** Requires distributional metrics, not just accuracy:
- Output length distribution before/after quantization
- Token diversity (unique tokens per response)
- KL divergence between float and quantized output distributions
- Calibration reliability (are confidence scores still meaningful?)

**Why it's insidious:** Users experience it as "the model feels worse" but can't articulate why. No single benchmark question fails -- the entire output distribution has shifted toward more generic, high-probability responses.

## Scripts in This Module

### 01_ptq_basics.py -- Post-Training Quantization from First Principles

Implements FP32 -> FP16 -> INT8 -> INT4 quantization manually, without relying on framework APIs. Shows exactly what happens at each precision level: how scale and zero-point are computed, how values get mapped to discrete levels, and where clipping occurs. Trains a small transformer on a synthetic task and measures accuracy, size, and reconstruction error at each precision.

**Key output:** A comparison table showing the precision-quality-size tradeoff.

### 02_quality_vs_latency.py -- The Pareto Frontier

Sweeps bit widths from 2 to 16 and maps the complete quality-vs-size frontier. Identifies the "knee" -- the precision level below which quality degradation accelerates. Produces a multi-panel plot saved as PNG.

**Key output:** The Pareto frontier plot. This is the artifact an eval engineer hands to the product team when they ask "what quality can we get at this size?"

### 03_mixed_precision.py -- Layer-wise Sensitivity Analysis

Quantizes one layer at a time while keeping everything else at FP32, measuring per-layer quality impact. Shows that attention projections and first/last layers tend to be more sensitive. Implements a simple sensitivity-threshold policy for mixed-precision assignment: sensitive layers at INT8, rest at INT4.

**Key output:** A sensitivity map and comparison showing mixed precision gets near-INT8 quality at near-INT4 size.

### 04_kv_cache_quantization.py -- The Other Half of Edge Optimization

Quantizes the KV cache (runtime state) separately from model weights (static parameters). Measures quality using attention-specific metrics: output divergence, attention pattern KL divergence, and top-k agreement. Computes practical context length implications -- quantizing KV cache from FP16 to INT4 can roughly quadruple the context window.

**Key output:** Context length estimates for real model configs on Snapdragon 8 Elite.

## Running the Scripts

```bash
# Each script is independently runnable
python 02_quantization/01_ptq_basics.py
python 02_quantization/02_quality_vs_latency.py
python 02_quantization/03_mixed_precision.py
python 02_quantization/04_kv_cache_quantization.py

# Dependencies: torch, numpy, matplotlib (for plots only)
# Everything runs on CPU -- no GPU required
```

## Connection to the Qualcomm Toolchain

The techniques in this module map directly to tools in the Qualcomm AI stack:

| This Module | Qualcomm Tool | Purpose |
|------------|---------------|---------|
| Manual quantization (01) | AIMET PTQ | Post-training quantization with calibration |
| Pareto frontier (02) | QNN model profiling | Size/latency/quality characterization |
| Sensitivity analysis (03) | AIMET per-layer analysis | Mixed-precision config generation |
| KV cache quantization (04) | QNN runtime config | Cache precision settings for inference |
| Quality metrics (all) | Evaluation framework | The framework this repo is building |

The scripts simulate what these tools do so you can understand the mechanics. In production, you'd use the Qualcomm tools for hardware-accurate results and validate using the diagnostic approach from Memo 4 (simulation-hardware gap).
