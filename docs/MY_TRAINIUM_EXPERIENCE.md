# How My Trainium Experience Maps to This Role

A structured mapping of prior work with AWS Trainium/Neuron SDK to the Qualcomm AI benchmarking engineer role, demonstrating transferable skills and methodology.

---

## The Core Parallel

Both roles involve the same fundamental loop:

```
PyTorch model → Compile for custom hardware → Measure what goes wrong → Fix it → Repeat
```

The hardware differs. The constraints differ. The methodology is the same.

---

## SDK-to-SDK Mapping

### Neuron SDK → QNN

AWS Neuron SDK compiles PyTorch models for Trainium and Inferentia accelerators. Qualcomm QNN compiles models for Hexagon HTP, Adreno GPU, and Kryo CPU. The conceptual flow is identical:

**Neuron path**: PyTorch → torch-neuronx trace/compile → Neuron compiled graph (.neff) → deploy on Trainium

**QNN path**: PyTorch → ONNX export → qnn-onnx-converter → qnn-model-lib-generator → deploy on Snapdragon

Both involve:
- A framework-specific export step (torch-neuronx tracing vs ONNX export)
- A hardware-specific compilation step (neuron-cc vs QNN compiler)
- An optimization pass that fuses operations, selects layouts, and maps to hardware units
- A runtime that manages execution on the accelerator

The failure modes are also identical:
- Some ops are not supported on the accelerator and must be handled (rewrite or fallback)
- Numerical precision changes during compilation can affect model quality
- Graph partitioning decisions affect whether data stays on-accelerator or bounces to host/CPU
- Compilation flags and options meaningfully impact performance

---

## Profiling: Compute-Bound vs Memory-Bound Analysis

### Neuron Experience

On Trainium, I used neuron-profile and Neuron Monitor to identify whether a workload was:
- **Compute-bound**: NeuronCore utilization high, memory bandwidth utilization low → the math units are the bottleneck → solution: reduce model complexity, use lower precision, or improve operator efficiency
- **Memory-bound**: NeuronCore utilization low, memory bandwidth utilization high → waiting for data → solution: reduce model size, compress activations, fuse operations to reduce memory traffic

This classification is the first and most important step in any optimization effort. Without it, you optimize the wrong thing.

### Mapping to Snapdragon

The same analysis applies directly on Snapdragon using Snapdragon Profiler:
- **Compute-bound on HTP**: HTP tensor cores busy, LPDDR bandwidth underutilized → rare for LLM decode but possible for prefill or vision models
- **Memory-bound on HTP**: HTP stalled waiting for data from LPDDR → the dominant case for LLM decode → optimization targets: smaller models, better quantization, weight compression, KV cache optimization
- **Fallback-bound**: Neither HTP compute nor LPDDR bandwidth is the bottleneck; instead, time is spent transferring data between HTP and CPU for unsupported ops → optimization target: eliminate fallback ops

The diagnostic methodology transfers completely. The specific counters and tools differ, but the analytical framework is identical.

---

## Operator Support Gaps and Fallback

### The Neuron Experience

One of the most common performance problems on Trainium was operator fallback. The Neuron compiler supports a large but incomplete subset of PyTorch operations. When an unsupported op is encountered:

1. The graph is partitioned: supported subgraphs run on NeuronCores, unsupported ops run on CPU
2. Data must be transferred from NeuronCore memory to host memory (slow)
3. The CPU executes the unsupported op (slow)
4. Data must be transferred back to NeuronCore memory (slow)
5. The next supported subgraph resumes on NeuronCores

A single unsupported op in the middle of a model can cut throughput by 5-10x due to the transfer overhead, even if the op itself is trivial.

**Debugging this**: Use neuron-profile to identify graph partitions. Look for CPU execution segments. Check the operator support matrix. Rewrite the unsupported op using supported primitives, or restructure the model to avoid it entirely.

### The Same Story on QNN

Qualcomm QNN has the same dynamic. The HTP supports a set of operations; unsupported ops fall back to GPU or CPU. Each fallback introduces:

1. Memory transfer from HTP-accessible memory to GPU/CPU-accessible memory
2. Execution on the fallback backend
3. Memory transfer back

The debugging approach is the same:
1. Profile with Snapdragon Profiler to identify per-layer backend assignment
2. Find ops assigned to CPU/GPU that should ideally be on HTP
3. Check if alternative op implementations exist that are HTP-compatible
4. If not, file a request with the QNN team for HTP support (or implement a custom op)
5. Measure the impact of each fallback to prioritize which to fix first

This is bread-and-butter work for a benchmarking engineer, and my Neuron experience maps directly.

---

## Hardware Counter Profiling

### Neuron Experience

Trainium exposes hardware performance counters through the Neuron profiling tools:
- NeuronCore compute utilization (percentage of peak FLOPS achieved)
- Memory bandwidth utilization (percentage of peak HBM bandwidth achieved)
- Pipeline stalls (instruction fetch, data dependency, memory latency)
- DMA transfer volumes and latency

I used these counters to build a model of where time was being spent and why. The process:
1. Collect counter data for a representative inference run
2. Calculate roofline position (am I compute-bound or memory-bound?)
3. Identify the gap between achieved and theoretical performance
4. Trace the gap to specific causes (cache misses, pipeline bubbles, memory bank conflicts)
5. Apply targeted optimizations
6. Re-measure to verify improvement

### Snapdragon Profiler Provides Similar Visibility

Snapdragon Profiler exposes:
- HTP utilization and throughput
- LPDDR bandwidth utilization (read/write, per-channel)
- Cache hit rates and miss penalties
- Power consumption per accelerator block
- Thermal state and throttling events

The analytical process is identical. The specific counters have different names and semantics, but the methodology -- measure, model, identify gap, optimize, re-measure -- is the same.

---

## The Research Methodology

### Decompose → Profile → Identify Bottleneck → Optimize → Re-Measure

This is not specific to any hardware platform. It is the universal methodology for performance engineering. My experience applying it:

1. **Decompose**: Break the workload into phases (prefill vs decode, attention vs FFN, data loading vs compute). Understand the theoretical requirements of each phase.

2. **Profile**: Measure actual performance of each phase. Collect hardware counters. Compare achieved vs theoretical.

3. **Identify Bottleneck**: Determine what is limiting performance. Is it compute? Memory bandwidth? Memory capacity? Operator fallback? Quantization overhead? Thermal throttling?

4. **Optimize**: Apply targeted optimization to the identified bottleneck. Do not optimize things that are not bottlenecks (this is the most common mistake in performance engineering).

5. **Re-Measure**: Verify that the optimization helped. Check for regression in other metrics (quality, power, latency variance). Confirm that the bottleneck has shifted (if you fixed the real bottleneck, something else should now be the new bottleneck).

This loop is the core of what a benchmarking engineer does, regardless of whether the target is Trainium, Snapdragon, H100, or Apple Neural Engine.

---

## Published Research: Rigorous Experimental Methodology

My published work, "Marginals Before Conditionals" (ICML 2026), demonstrates the experimental rigor required for this role:

- **Systematic evaluation**: Not just showing that something works, but characterizing WHEN and WHY it works, and when it does not
- **Controlled comparisons**: Isolating variables to attribute performance differences to specific causes
- **Statistical rigor**: Proper uncertainty quantification, not just point estimates
- **Reproducibility**: Documenting methodology precisely enough that results can be independently verified

This research methodology translates directly to benchmarking:
- A benchmark report must characterize when a model performs well and when it degrades, not just report a single number
- Performance differences between configurations must be attributed to specific causes (quantization, operator fallback, thermal throttling), not just observed
- Results must include variance and confidence intervals, not just means
- Methodology must be documented well enough for others to reproduce

---

## The Key Transferable Skill: Systematic Evaluation Under Constraints

The deepest parallel between Trainium work and Qualcomm benchmarking is the constraint-driven nature of both:

**Trainium constraints**:
- Fixed NeuronCore architecture (cannot change the hardware)
- Limited operator support (must work within what the compiler supports)
- Specific memory hierarchy (HBM on-chip, DDR off-chip)
- Compilation time vs runtime performance tradeoffs

**Snapdragon constraints**:
- Fixed HTP architecture (cannot change the hardware)
- Limited operator support (must work within what QNN supports)
- Severe memory constraints (LPDDR only, shared with OS)
- Power and thermal limits (5W envelope, no active cooling)

In both cases, the engineer cannot change the hardware. The skill is in understanding the hardware deeply enough to make the software conform to what the hardware does well, while working around what it does poorly. This requires:

1. **Deep hardware understanding**: Knowing not just the specs but the microarchitecture -- what access patterns are fast, what causes stalls, where the bandwidth bottlenecks are
2. **Software flexibility**: Ability to restructure models, rewrite operations, and adjust compilation strategies to match hardware strengths
3. **Measurement discipline**: Always measuring, never assuming. Performance intuition is wrong often enough that measurement is non-negotiable
4. **Communication clarity**: Translating hardware-level findings into actionable guidance for model developers, product teams, and leadership

These skills are not hardware-specific. They are the core competencies of a performance engineer working at the hardware-software boundary, which is exactly what the Qualcomm benchmarking role requires.

---

## What I Would Need to Learn

Intellectual honesty requires acknowledging gaps:

- **QNN/QAIRT API specifics**: I have not written QNN code. The concepts transfer, but API fluency requires hands-on time.
- **Hexagon HTP microarchitecture**: I understand it at the spec-sheet level, not the pipeline-stall level. Deep optimization requires deeper hardware knowledge that comes from working with the silicon team.
- **Android/mobile deployment context**: My experience is server-side (EC2, SageMaker). Mobile deployment has additional concerns: app lifecycle, background process management, OEM-specific behaviors.
- **Qualcomm-specific quantization quirks**: Every hardware target has quantization edge cases (asymmetric vs symmetric, per-channel vs per-tensor, specific rounding behaviors). These require hands-on experimentation to learn.

These are learnable in weeks, not months. The methodology is in place; the specifics are details.

---

*This document maps prior experience to the target role for interview preparation. All claims about prior work are accurate and verifiable.*
