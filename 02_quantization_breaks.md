# Memo 2: Quantization — When Compression Breaks

## The Problem in One Sentence

Quantization is the primary tool for fitting models onto edge devices, but its failure modes are poorly understood and poorly evaluated.

## What Quantization Actually Does

Quantization replaces continuous floating-point values with a small set of discrete levels. INT8 gives you 256 levels. INT4 gives you 16. Each layer gets a **scale** (bucket width) and **zero-point** (offset) that define how floating-point values map to integers and back.

The evaluation question is not "does quantization work" — it does, broadly. The question is: **where does it break, and how do you detect the break before it reaches the user?**

## The Three Failure Modes

### Failure Mode 1: The Uniform Drop

Accuracy drops uniformly across all tasks by 1-2%. Perplexity increases slightly. This is the "expected" cost of quantization and is usually acceptable.

**Cause:** Every layer loses a small amount of information. The errors are distributed and partially cancel out.

**Detection:** Standard benchmarks catch this. Perplexity, task accuracy, F1 — any aggregate metric will show the drop.

**Not interesting.** This is the easy case.

### Failure Mode 2: The Selective Collapse

Overall accuracy drops only 1%, but performance on a specific task category collapses — mathematical reasoning drops 15%, or code generation produces syntactically invalid output 3x more often, or the model starts hallucinating entity names.

**Cause:** Certain capabilities are encoded in a small number of layers or attention heads that happen to be quantization-sensitive. Aggregate metrics average over many tasks, masking the collapse of a specific one.

**Detection:** This is where standard evaluation fails. You need **task-stratified evaluation** — break your test suite into capability categories and report per-category metrics. A 1% aggregate drop that hides a 15% drop in math is a shipping-blocking bug that a single perplexity number will never catch.

**Relevant technique:** Per-layer sensitivity analysis. Quantize one layer at a time, keep the rest in float, measure task-specific accuracy for each. This produces a sensitivity map: which layers, when quantized, cause which capabilities to degrade. This map directly informs mixed-precision strategies — keep sensitive layers in INT8, quantize the rest to INT4.

### Failure Mode 3: The Distribution Shift

The model's output distribution subtly shifts in ways that aggregate metrics don't capture. It becomes slightly more repetitive. It favors shorter responses. It loses the ability to generate rare tokens. The model "sounds" different even though accuracy benchmarks look fine.

**Cause:** Quantization noise preferentially affects low-probability outputs. Rare tokens sit in the tail of the softmax distribution, and small perturbations to logits can push them below the sampling threshold entirely. The model gravitates toward higher-probability (more generic) outputs.

**Detection:** This requires distributional evaluation metrics, not just accuracy:
- **Output length distribution** before and after quantization
- **Token diversity** (unique tokens per response)
- **KL divergence** between float and quantized output distributions, measured per-token
- **Calibration** — are the model's confidence scores still reliable?

## The Evaluation Framework I'd Build

```
┌──────────────────────────────────────────────────┐
│              Quantization Eval Pipeline            │
├──────────────────────────────────────────────────┤
│                                                    │
│  1. Baseline (float model)                         │
│     ├── Aggregate metrics (perplexity, accuracy)   │
│     ├── Per-task metrics (math, code, QA, safety)  │
│     └── Distributional metrics (KL, diversity)     │
│                                                    │
│  2. Per-layer sensitivity sweep                    │
│     └── For each layer: quantize it alone,         │
│         measure per-task delta                     │
│                                                    │
│  3. Full quantization (PTQ or QAT)                 │
│     ├── Same metric suite as baseline              │
│     ├── Regression flags (per-task thresholds)     │
│     └── Distribution shift flags                   │
│                                                    │
│  4. On-device validation                           │
│     ├── Compare simulation vs real hardware         │
│     ├── Per-layer output divergence                │
│     └── Latency + memory profiling                 │
│                                                    │
│  5. Regression report                              │
│     ├── Pass/fail per metric                       │
│     ├── Root cause (which layers, which tasks)     │
│     └── Recommended action                         │
│                                                    │
└──────────────────────────────────────────────────┘
```

## Connection to My Work

My research on training dynamics is, at a deep level, about the same phenomenon. During training, models navigate loss landscapes with saddle points, flat regions, and sharp minima. Quantization perturbs the model's position in weight space. If a model sits in a **sharp minimum** — where small perturbations cause large loss increases — it will be quantization-sensitive. If it sits in a **flat minimum**, it will be robust.

This is why QAT works: fine-tuning with quantization noise effectively moves the model toward flatter minima that tolerate the perturbation. And it's why per-layer sensitivity varies — different layers occupy different regions of the loss landscape.

My experience studying how models respond to perturbations (the gradient cancellation and phase transition work) gives me intuition for predicting which layers will be sensitive. Layers near sharp phase boundaries in the loss landscape — the ones that "snap" during training — are likely the same ones that snap during quantization.

## Open Questions

- **Quantization-aware benchmarks.** Current benchmarks like MMLU and HumanEval were not designed to test quantization sensitivity. We need benchmark suites specifically designed to probe failure modes 2 and 3 — tasks that stress rare capabilities, edge cases, and calibration. Does such a benchmark exist? If not, building one seems high-value.

- **Dynamic precision under load.** Could a runtime switch precision per-layer based on the input? Easy queries get full INT4 (fast, cheap). Hard queries get selective INT8 on sensitive layers (slower, more accurate). Evaluating whether this is worth the complexity overhead is an open question.

- **INT4 for LLMs on edge.** The jump from INT8 to INT4 is where most models fall apart. Techniques like GPTQ and AWQ help, but evaluation of INT4 models on edge hardware — specifically on the Hexagon HTP — is not well-characterized in the public literature. What's the actual accuracy-latency frontier for INT4 on Snapdragon?
