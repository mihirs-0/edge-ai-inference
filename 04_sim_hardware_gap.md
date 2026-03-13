# Memo 4: The Simulation-Hardware Gap

## The Problem in One Sentence

A model that looks fine in quantization simulation can degrade significantly on real hardware, and most evaluation pipelines don't catch this until deployment.

## Why the Gap Exists

Quantization simulation (e.g., AIMET's QuantSim) approximates what quantized hardware will do. It inserts "fake quantization" nodes into the computation graph — quantize to INT8, immediately dequantize back to float, continue computation in float. This mimics the information loss from quantization without actually running integer arithmetic.

The approximation breaks down for several reasons:

**1. Accumulator precision differs.** In simulation, matrix multiplications happen in FP32. On real hardware (Hexagon HTP), INT8 × INT8 accumulates into INT32, which then gets rescaled. The rounding behavior at each stage — input quantization, accumulation, output rescaling — introduces compounding errors that simulation doesn't perfectly replicate.

**2. Operator fusion changes quantization boundaries.** The QNN compiler fuses operations for efficiency — Conv + ReLU + Quantize might become a single fused kernel. This changes where quantization boundaries fall relative to the simulation, which assumed unfused operations. The effective quantization noise profile shifts.

**3. Hardware-specific numerics.** Different backends (CPU, GPU, HTP) can produce slightly different results for the same quantized model due to differences in instruction-level rounding behavior, reduction ordering in dot products, and how they handle edge cases (overflow, underflow, denormals).

**4. Memory layout and scheduling.** Simulation runs on a desktop GPU or CPU with abundant memory. On-device, the runtime may need to tile large tensors, process them in chunks, and accumulate partial results. This tiling can introduce additional rounding at chunk boundaries.

## The Diagnostic Framework

When simulation and hardware disagree, the question is: **where in the model does the divergence originate?**

```
For each layer L in the model:
    1. Feed identical input to simulation and on-device runtime
    2. Capture layer L's output from both
    3. Compute divergence: MSE, max absolute error, cosine similarity
    4. Track cumulative divergence across layers

Output: a per-layer divergence profile
```

This profile tells you:
- **If divergence is uniform:** probably a systematic numerical difference (accumulator precision). You might be able to compensate by adjusting calibration parameters.
- **If divergence spikes at specific layers:** those layers have a specific sensitivity to the hardware-simulation mismatch. Investigate: is it operator fusion? Is it a specific op type (e.g., LayerNorm, Softmax) that behaves differently on the HTP?
- **If divergence accumulates gradually:** small per-layer errors compounding. Consider mixed-precision — keep early layers in higher precision to prevent error propagation.

## Connection to My Work

This problem is structurally identical to something I encountered in my research. I had a metric (convergence time) that looked clean in one experimental setup but changed when I moved to a different configuration. The "simulation" was my original experiment design. The "hardware" was the deconfounded design. The gap existed because a variable I wasn't controlling (dataset size) was influencing the result differently across setups.

The diagnostic approach was the same: decompose the pipeline, measure intermediate values at each stage, and find where the two setups diverge. In the experiment, the divergence originated at the data generation step (D was covarying with K). In the quantization case, the divergence originates at specific layers or operators where simulation fails to replicate hardware behavior.

The lesson is general: **any time you have a simulation-to-reality gap, the debugging strategy is to measure intermediate states in both environments and find the point of divergence.** This is true for quantization simulation vs. hardware, for training vs. inference behavior, and for benchmark performance vs. real-world performance.

## What I'd Build

An automated simulation-hardware validation stage in the evaluation pipeline:

1. **Reference capture.** Run a representative input set through the simulation. Save per-layer activations.
2. **On-device capture.** Run the same inputs on the target hardware. Save per-layer activations via QNN's profiling/debugging interface.
3. **Divergence analysis.** Compute per-layer divergence metrics. Flag any layer exceeding a threshold.
4. **Automated triage.** For flagged layers, check: is it a known operator issue? Is it fusion-related? Is it a calibration issue that can be adjusted?
5. **Confidence score.** Assign a "simulation fidelity" score to each model deployment: how much can you trust the simulation numbers?

This turns the simulation-hardware gap from a "deploy and pray" situation into a measurable, debuggable quantity.

## Open Questions

- **Simulation fidelity benchmarks.** Has anyone systematically measured the simulation-hardware gap across model families on Qualcomm hardware? Characterizing the typical magnitude and distribution of this gap would help set expectations and thresholds.

- **Calibration data sensitivity.** The gap might depend on what calibration data you used. If your calibration set doesn't represent the true input distribution, the quantization encodings are suboptimal, and the gap widens. How sensitive is the gap to calibration quality? Is there a way to detect under-calibration from the divergence profile?

- **Feedback-loop calibration.** Could you use on-device profiling data to refine the simulation? Run the model on hardware, measure where simulation diverges, and adjust simulation parameters to better match. This would require an instrumented pipeline that cycles between simulation and hardware validation.
