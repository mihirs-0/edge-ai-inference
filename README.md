# Edge AI Inference: An Evaluation Engineer's Cookbook

**Mihir Sahasrabudhe**
M.S. Information Sciences, UIUC | [mihirss2@illinois.edu](mailto:mihirss2@illinois.edu)

---

This repository is a walkthrough-able demonstration of how I think about evaluating AI models for edge deployment. Every notebook and script is heavily commented with reasoning — not just what the code does, but WHY each design choice was made, tied back to the hardware constraints that motivate it.

The repo is structured as a technical notebook: working through problems from first principles, from the physics of the memory wall through quantization, KV-cache management, benchmarking framework design, and agentic AI evaluation on constrained devices.

## The Core Problem

Running AI inference on edge devices is a constrained optimization problem:

```
maximize    model_quality(task)
subject to  memory(model + kv_cache + runtime) ≤ device_budget
            latency(prefill + decode) ≤ user_tolerance
            power(sustained_inference) ≤ thermal_envelope
```

## The Through-Line

LLM inference is memory-bound, especially decode. On edge devices, this constraint is 40-50x worse than datacenter because LPDDR has a fraction of HBM bandwidth. Every optimization technique — quantization, KV cache compression, MoE expert offloading, model tiering to flash, hybrid edge-cloud inference — is a different strategy for operating within this bandwidth budget.

The benchmarking framework built here measures where each strategy sits on the quality-latency-memory Pareto frontier, giving chip designers and OEM partners the data they need to make deployment decisions.

## Key Numbers

| Metric | Datacenter (H100) | Edge (Snapdragon 8 Elite) |
|--------|-------------------|---------------------------|
| Memory type | HBM3E | LPDDR5 |
| Bandwidth | 3.35 TB/s | ~50 GB/s |
| Capacity | 80 GB dedicated | 6 GB available (shared) |
| Compute | 3958 TFLOPS FP8 | 75 TOPS INT8 |
| Power | 700W sustained | 5W sustained |
| Batch size | 64-256 | 1 (single user) |
| Max model (INT4) | 300B+ | 7-13B |

## Repository Structure

### Foundations → Measurement → Optimization → Synthesis

```
00_foundations/          Establish the physics: memory wall, roofline, bandwidth math
01_profiling/            Measurement methodology: profiling, operator breakdown
02_quantization/         Primary optimization lever: PTQ, mixed precision, quality tradeoffs
03_kv_cache/             Primary edge constraint: cache sizing, compression, context limits
04_benchmarking_framework/  Synthesize into a reusable evaluation harness
05_edge_specific/        Edge-only constraints: thermal, heterogeneous compute, model tiering
06_agentic_eval/         Agentic AI workloads: RAG, tool calling, hybrid edge-cloud
07_moe_on_edge/          MoE implications: expert offloading, dense vs sparse tradeoffs
```

### Memos (Conceptual Deep Dives)

| # | Memo | Core Question |
|---|------|--------------|
| 1 | [The Memory Wall](01_memory_wall.md) | Why is memory — not compute — the binding constraint? |
| 2 | [Quantization Breaks](02_quantization_breaks.md) | How do you detect when compression fails silently? |
| 3 | [Agentic AI on Edge](03_agentic_eval.md) | What does rigorous agent evaluation look like under hardware constraints? |
| 4 | [Simulation-Hardware Gap](04_sim_hardware_gap.md) | Why do quantization-simulated models fail on real hardware? |
| 5 | [When Metrics Lie](05_metrics_lie.md) | How to recognize when your benchmarks answer the wrong question |

### Reference Documents

| Document | Contents |
|----------|----------|
| [Hardware Context](docs/HARDWARE_CONTEXT.md) | Supply chain dynamics, why edge AI is existential |
| [Inference Challenges](docs/INFERENCE_CHALLENGES.md) | Patterson/Ma paper synthesis |
| [Edge vs Datacenter](docs/EDGE_VS_DATACENTER.md) | Systematic comparison |
| [Qualcomm Stack Notes](docs/QUALCOMM_STACK_NOTES.md) | QNN, QAIRT, SNPE research notes |
| [My Trainium Experience](docs/MY_TRAINIUM_EXPERIENCE.md) | How prior work maps to this role |

## Running the Code

```bash
pip install -r requirements.txt

# Each script is independently runnable
python 00_foundations/01_inference_anatomy.py
python 00_foundations/02_roofline_analysis.py
# ... etc.

# Scripts use small models (GPT-2, TinyLlama, or hand-coded transformers)
# Everything runs on a laptop CPU — the insights transfer, the physics is the same.
```

## Build Progression

Each module builds on the previous:
1. **Foundations** — establish the physics (why decode is memory-bound)
2. **Profiling** — establish measurement methodology
3. **Quantization** — the primary optimization lever for edge
4. **KV Cache** — the primary constraint on context length
5. **Benchmarking Framework** — synthesize into reusable tools
6. **Edge-Specific** — thermal, heterogeneous compute, model tiering
7. **Agentic Eval** — RAG, agents, hybrid inference workloads
8. **MoE on Edge** — mixture-of-experts implications

---

*This is a living document. It reflects how I think about problems, not a claim to have solved them.*
