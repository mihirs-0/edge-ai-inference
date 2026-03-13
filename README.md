# Edge AI Inference: An Evaluation Engineer's Cookbook

**Mihir Sahasrabudhe**
M.S. Information Sciences, UIUC | [mihirss2@illinois.edu](mailto:mihirss2@illinois.edu)

---

This repository captures how I think about the problem of evaluating AI models for edge deployment — from the hardware constraints that make it hard, to the evaluation methodology that tells you whether your solution actually works, to the open challenges where I think new frameworks are needed.

It's structured as a set of interconnected memos, each exploring a specific piece of the problem. They draw on my research and project experience, connect to the broader landscape of on-device AI, and propose evaluation approaches for challenges I find genuinely interesting.

## The Core Problem

Running AI inference on edge devices is a constrained optimization problem:

```
maximize    model_quality(task)
subject to  memory(model + kv_cache + runtime) ≤ device_budget
            latency(prefill + decode) ≤ user_tolerance
            power(sustained_inference) ≤ thermal_envelope
```

Every technique in the edge AI toolkit — quantization, pruning, distillation, architectural modifications like GQA — is a different way of navigating this tradeoff space. **Evaluation** is how you know where you actually are in that space, and whether you've made a real improvement or just moved the problem somewhere you aren't measuring.

## Contents

### Memos

| # | Memo | Core Question |
|---|------|--------------|
| 1 | [The Memory Wall and What It Means for Evaluation](memos/01_memory_wall.md) | Why is memory — not compute — the binding constraint for on-device LLM inference, and what should we measure? |
| 2 | [Quantization: When Compression Breaks](memos/02_quantization_breaks.md) | How do you evaluate whether a quantized model is "good enough," and how do you diagnose it when it isn't? |
| 3 | [Evaluating Agentic AI on the Edge](memos/03_agentic_eval.md) | What does a rigorous evaluation framework look like for an LLM that takes actions, not just generates text? |
| 4 | [The Simulation-Hardware Gap](memos/04_sim_hardware_gap.md) | Why do models that look fine in quantization simulation fail on real hardware, and how do you close that gap? |
| 5 | [Lessons from Benchmarking: When Your Metrics Lie](memos/05_metrics_lie.md) | What I learned from building an evaluation framework that produced a clean result — which turned out to be wrong. |

### Notebooks (Conceptual)

| Notebook | Description |
|----------|-------------|
| [KV-Cache Budget Calculator](notebooks/kv_cache_calculator.py) | Compute memory requirements and maximum context length for any model config under device constraints |
| [Quantization Simulator](notebooks/quantization_sim.py) | Compare symmetric vs asymmetric, per-tensor vs per-channel quantization on realistic weight distributions |
| [Latency Decomposition Profiler](notebooks/latency_profiler.py) | Template for decomposing inference into prefill/decode and identifying compute-bound vs memory-bound regimes |

---

*This is a living document. It reflects how I think about problems, not a claim to have solved them.*
