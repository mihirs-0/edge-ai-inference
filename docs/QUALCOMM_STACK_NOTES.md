# Qualcomm AI Stack: Research Notes

Notes on Qualcomm's AI software stack for on-device inference, covering QNN, QAIRT, SNPE, and related tools. Written from the perspective of someone with deep experience in analogous tooling (AWS Neuron SDK) but without hands-on Qualcomm experience.

---

## Disclaimer

I do not have hands-on Qualcomm experience, but the workflow mirrors Neuron SDK: define model → compile for target → profile → optimize → recompile. The concepts, failure modes, and debugging approaches transfer directly. These notes are based on public documentation, developer guides, and technical talks.

---

## The Tool Stack

### QNN (Qualcomm Neural Network SDK)

**What it does**: QNN is the current-generation SDK for deploying neural networks on Qualcomm hardware. It is a compiler and runtime framework that takes a trained model and produces an optimized binary that runs on Snapdragon accelerators.

**Key capabilities**:
- Model compilation: Converts models from framework-neutral formats (ONNX, TFLite) into QNN-optimized graphs
- Runtime: Loads compiled models and executes them on target hardware (HTP, GPU, or CPU)
- Backend abstraction: Same API targets different accelerators; the backend selection determines which hardware executes each operation
- Quantization support: Post-training quantization (PTQ) integrated into the compilation flow
- Operator library: Pre-optimized implementations of common neural network operations for each backend

**Backends**:
- `QNN_HTP` -- Hexagon Tensor Processor (NPU). Highest throughput for quantized models. Primary target for production inference.
- `QNN_GPU` -- Adreno GPU. Good for floating-point models. Secondary target.
- `QNN_CPU` -- Kryo CPU. Fallback for unsupported operations. Slowest.
- `QNN_DSP` -- Legacy Hexagon DSP. Predecessor to HTP.

### QAIRT (Qualcomm AI Runtime)

**What it does**: QAIRT is the unified runtime layer that sits beneath QNN. It provides:
- Hardware abstraction across Snapdragon generations
- Memory management (allocation, buffer sharing between accelerators)
- Execution scheduling (which ops run on which backend)
- Power management integration (thermal-aware execution)

QAIRT is the layer a benchmarking engineer interacts with when measuring end-to-end inference performance, as it handles the actual dispatch and execution.

### SNPE (Snapdragon Neural Processing Engine)

**What it does**: SNPE is the predecessor to QNN. It provided similar functionality (model conversion, runtime, profiling) but with a different API and more limited scope. SNPE is being deprecated in favor of QNN, but many existing deployments and documentation still reference it.

**Relationship to QNN**: SNPE → QNN is analogous to TensorRT Legacy → TensorRT 10, or Neuron SDK 1.x → 2.x. The concepts are the same; the APIs and optimizations improved.

### AIMET (AI Model Efficiency Toolkit)

**What it does**: AIMET is Qualcomm's open-source toolkit for model compression and quantization, separate from QNN. It operates at the PyTorch/TensorFlow level (before compilation) and provides:
- Quantization-Aware Training (QAT): Fine-tune a model with simulated quantization to preserve accuracy
- Post-Training Quantization (PTQ): Quantize a trained model without retraining (faster but lower quality)
- Cross-layer equalization: Redistribute weight ranges across layers to improve quantization
- Bias correction: Adjust biases to compensate for quantization error
- AdaRound: Learned rounding for PTQ that is better than naive round-to-nearest

**Why AIMET matters**: The quality gap between FP16 and INT4 can be large. AIMET's techniques help close that gap. For a benchmarking engineer, understanding AIMET's output is essential: a poorly quantized model will show good latency but terrible accuracy, which is a false positive.

### Snapdragon Profiler

**What it does**: On-device profiling tool that provides:
- Layer-by-layer execution timing (which ops are slow)
- Backend utilization (what percentage of time is spent on HTP vs GPU vs CPU)
- Memory bandwidth utilization (how much of theoretical bandwidth is achieved)
- Power consumption per inference
- Thermal state monitoring
- Hardware counter access (cache misses, stalls, utilization)

**Analogous to**: AWS Neuron Profiler (neuron-profile), NVIDIA Nsight Systems, Android Systrace for neural network workloads.

---

## The Deployment Pipeline

```
Step 1: Train in PyTorch (or obtain pre-trained model)
    |
    v
Step 2: (Optional) AIMET quantization-aware training in PyTorch
    |      - Calibration with representative dataset
    |      - QAT fine-tuning for N epochs
    |      - Export quantized model
    |
    v
Step 3: Export to ONNX
    |      - torch.onnx.export() or torch.export → ONNX
    |      - Verify ONNX model correctness (onnxruntime inference)
    |      - Ensure all ops have ONNX equivalents
    |
    v
Step 4: QNN Model Conversion
    |      - qnn-onnx-converter: ONNX → QNN model (.cpp or .bin)
    |      - Specify target backend (HTP, GPU, CPU)
    |      - If no AIMET: apply PTQ here (calibration data required)
    |      - Handle unsupported ops (custom op registration or fallback)
    |
    v
Step 5: QNN Model Compilation
    |      - qnn-model-lib-generator: Compile model into shared library
    |      - Target-specific optimizations (Snapdragon generation)
    |      - Graph optimizations (op fusion, layout transformation)
    |
    v
Step 6: On-Device Execution
    |      - qnn-net-run: Run compiled model on device
    |      - Load model, allocate buffers, execute inference
    |      - Measure latency, throughput, memory usage
    |
    v
Step 7: Profiling
    |      - Snapdragon Profiler: detailed per-layer analysis
    |      - Identify bottleneck ops, backend fallbacks, memory stalls
    |      - Compare achieved vs theoretical bandwidth
    |
    v
Step 8: Optimize and Iterate
           - Adjust quantization parameters
           - Replace unsupported ops with supported alternatives
           - Tune graph partitioning across backends
           - Re-measure, compare against baseline
```

---

## Where Quantization Happens

Quantization can be applied at two distinct points, and the choice has significant quality and workflow implications:

### Path A: AIMET (Pre-Compilation Quantization)

```
PyTorch Model → AIMET QAT/PTQ → Quantized PyTorch Model → ONNX → QNN
```

- Higher quality: QAT allows the model to learn to compensate for quantization error
- More expensive: Requires calibration data, training infrastructure, and iteration
- Best for production models where quality matters

### Path B: QNN PTQ (At-Compilation Quantization)

```
PyTorch Model → ONNX (FP32) → QNN Converter with PTQ → Quantized QNN Model
```

- Lower quality: Naive PTQ without model fine-tuning
- Faster: No retraining required, just calibration data
- Suitable for rapid prototyping and initial benchmarking

### For a Benchmarking Engineer

Both paths need to be benchmarked. The typical workflow:

1. Start with QNN PTQ for fast initial numbers (latency, throughput)
2. Measure quality degradation vs FP32 baseline
3. If quality is unacceptable, work with model team to apply AIMET QAT
4. Re-benchmark the AIMET-quantized model
5. Report the full picture: latency AND quality at each quantization level

---

## Hardware Targets: HTP vs GPU vs CPU

### Hexagon HTP (Tensor Processor)

- **Purpose-built for quantized neural network inference**
- Supports INT8 and INT4 natively
- Highest throughput for quantized models (up to 75 TOPS INT8 on Snapdragon 8 Elite)
- VLIW + vector architecture optimized for tensor operations
- Has dedicated weight decompression hardware
- Limited FP support (FP16 available but slower)
- Some ops not supported → fall back to GPU or CPU

**When ops run here**: Convolutions, matrix multiplications, common activations (ReLU, GELU), normalization -- the core ops that dominate inference time.

### Adreno GPU

- **General-purpose parallel compute**
- Good FP16 and FP32 performance
- OpenCL and Vulkan compute shader support
- Better for operations that need floating-point precision
- Higher power consumption per operation than HTP
- Shared with display rendering (potential contention)

**When ops run here**: Operations not supported on HTP that have GPU implementations. Can also run full models in FP16 if quantization is not acceptable.

### Kryo CPU

- **General-purpose sequential compute**
- ARM Cortex-X cores (high performance) + Cortex-A cores (efficiency)
- Highest flexibility: can run any operation
- Lowest throughput for tensor operations
- Used as fallback when ops are not supported on HTP or GPU

**When ops run here**: Custom ops, unusual activation functions, pre/post-processing. If a layer falls back to CPU, it often becomes the bottleneck for the entire model.

### The Fallback Problem

This is directly analogous to the Neuron SDK experience. On AWS Trainium/Inferentia:
- Most standard ops compile to Neuron (the accelerator)
- Some ops (custom activations, unusual normalizations, dynamic shapes) fall back to CPU
- CPU fallback introduces a data transfer penalty (accelerator → host memory → CPU → host memory → accelerator)
- A single CPU fallback op can destroy overall performance

On Qualcomm, the same pattern applies:
- Most standard ops run on HTP
- Unsupported ops fall back to GPU or CPU
- Each fallback requires data transfer between accelerator memories
- Identifying and eliminating fallback ops is a primary optimization task

**Benchmarking implication**: Must profile per-layer backend assignment. A model that runs 95% on HTP and 5% on CPU may spend 50% of its time on that 5% due to transfer overhead.

---

## What a Benchmarking Engineer Does Day-to-Day

Based on the job description and analogous roles:

### Core Loop

1. **Receive a model** (from research team, partner, or open-source)
2. **Convert and compile** for target Snapdragon hardware
3. **Run initial benchmarks** (latency, throughput, memory, power)
4. **Profile** to identify bottlenecks (which layers, which backends, which resources)
5. **Diagnose** (memory-bound? compute-bound? fallback ops? quantization issues?)
6. **Optimize** (adjust quantization, replace ops, tune graph partitioning)
7. **Re-benchmark** and compare against baseline
8. **Document and report** findings to stakeholders

### Key Metrics to Track

- **Time to First Token (TTFT)**: How long from request to first output token (prefill time)
- **Token generation rate**: Tokens per second during decode (inter-token latency)
- **End-to-end latency**: Total time for a complete inference request
- **Peak memory usage**: Maximum LPDDR consumed during inference
- **Power consumption**: Watts during sustained inference
- **Thermal throttling onset**: How long before performance degrades from heat
- **Quality metrics**: Accuracy, perplexity, or task-specific metrics vs FP32 baseline

### Reporting Cadence

- Per-model benchmark reports when new models are evaluated
- Regression testing when SDK/firmware updates change performance
- Competitive analysis comparing against MediaTek, Apple, Samsung equivalents
- Trend analysis across Snapdragon generations

---

## Mapping to Neuron SDK Experience

| Concept | AWS Neuron SDK | Qualcomm QNN |
|---------|---------------|--------------|
| Target hardware | Trainium / Inferentia NeuronCores | Hexagon HTP |
| Compiler | neuron-cc / torch-neuronx | qnn-onnx-converter + qnn-model-lib-generator |
| Runtime | Neuron Runtime | QAIRT / QNN Runtime |
| Profiler | neuron-profile / Neuron Monitor | Snapdragon Profiler |
| Quantization | torch-neuronx quantization | AIMET + QNN PTQ |
| Operator fallback | NeuronCore → CPU fallback | HTP → GPU/CPU fallback |
| Model format | Neuron compiled graph (.neff) | QNN compiled model (.so / .bin) |
| Deployment | SageMaker / EC2 inf instances | On-device via Android app / QNN API |
| Batch processing | Yes (key optimization lever) | No (batch size 1 on mobile) |

The workflow is structurally identical. The constraints differ (edge power/memory vs datacenter throughput), but the methodology -- decompose, profile, identify bottleneck, optimize, re-measure -- is the same.

---

*These notes represent synthesized research for interview preparation. I have not used QNN, QAIRT, or Snapdragon Profiler directly, but the workflow maps closely to my hands-on experience with AWS Neuron SDK and similar hardware-specific AI toolchains.*
