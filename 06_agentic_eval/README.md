# 06: Agentic AI Evaluation on Edge Devices

## Why This Module Exists

Qualcomm's AI Stack isn't just about running a chatbot on your phone. The product vision is **agentic**: a phone assistant that reads your emails, manages your calendar, sends messages, searches the web, and synthesizes information — all while keeping your data private on-device. This module evaluates whether that vision is feasible today, where it breaks, and what needs to improve.

RAG is in the job description because it's Qualcomm's privacy pitch: process your documents locally, no cloud, no data exfiltration. But RAG on edge has a memory problem that most demos gloss over. Agentic tool-calling has a latency problem that benchmarks don't measure. And the practical architecture — hybrid edge-cloud — has a routing problem that determines the entire user experience.

## The Scripts

### `01_rag_memory_profile.py` — RAG Memory Analysis

Profiles the memory footprint of a complete on-device RAG pipeline: embedding model + vector index + LLM weights + KV cache. The key finding: **KV cache is the dominant memory cost in RAG, not the retrieval index.** A 50K-vector index costs ~28MB. Ten retrieved chunks cost ~140MB in KV cache for a 3B model. Each 512-token chunk undergoes a ~14,000x memory amplification from raw text to KV cache entries across all transformer layers.

The script calculates the maximum number of RAG chunks that fit on each Snapdragon device, models the latency impact of context growth on decode speed, and evaluates optimization strategies (KV cache quantization, model downsizing, chunk size tuning).

### `02_tool_calling_latency.py` — Tool-Calling Latency Profiler

Simulates three agent architectures (single-call, ReAct, tree-of-thought) and profiles where time goes in the agentic loop. The key finding: **LLM inference dominates agent latency, not tool execution.** For local tools (calendar, contacts), 80-95% of wall-clock time is the model deciding what to do, not doing it. Calendar APIs return in 10ms; the model takes 500ms to decide to call them.

The script compares architectures across task complexities, models the latency tax of JSON parsing failures (5-15% malformed tool calls from quantized models), and maps task latencies to UX acceptability thresholds.

### `03_hybrid_edge_cloud.py` — Hybrid Edge-Cloud Simulation

Models the split inference architecture where a small on-device model handles routing and simple tasks while complex reasoning goes to the cloud. Simulates 200 queries across 5 network conditions (WiFi, 5G, 4G, 3G, offline) with three strategies (edge-only, cloud-only, hybrid).

The key finding: **the router is the product differentiator, not the model.** Improving router accuracy from 85% to 95% saves more aggregate latency than optimizing inference speed. The script generates comparison plots (`hybrid_latency_comparison.png`, `decision_boundary.png`) showing the quality-latency trade-off across network conditions.

### `04_agent_e2e_benchmark.py` — End-to-End Agent Benchmark

Defines 11 benchmark tasks across 5 difficulty levels with explicit resource requirements and success criteria. Simulates execution on three Snapdragon devices, measuring task completion rate, latency, memory, structured output compliance, and error recovery.

The key finding: **structured output compliance is the #1 edge agent failure mode.** A model with 95% JSON compliance on a 5-step task has only 77% chance of producing valid output at every step. Standard text benchmarks (perplexity, BLEU) miss this entirely.

## Key Concepts

### Privacy Argument for On-Device RAG

The entire value proposition of edge RAG is that documents never leave the device. Medical records, financial statements, personal emails — all searchable by a local model without cloud exposure. But this privacy guarantee comes with hard memory constraints: every retrieved chunk inflates the KV cache, and LPDDR is finite. The engineering challenge is maximizing retrieval quality within the memory budget.

### Memory Implications of Retrieval-Augmented Generation

RAG's memory cost is multiplicative, not additive. Each retrieved chunk (typically 512 tokens) doesn't just cost its raw token memory — it creates KV cache entries across every layer of the transformer. For a 28-layer model with 8 KV heads and 128-dim heads:

```
Per-chunk KV cache = 2 * 28 * 8 * 128 * 512 * 2 bytes = ~14.6 MB
```

Ten chunks = ~146 MB of KV cache, on top of model weights (~3GB for a 3B INT8 model). On a device with 4-6 GB available, this is the binding constraint.

### Tool-Calling Overhead and Multi-Step Latency

An agentic loop requires multiple sequential LLM inference calls. Each call processes a growing context (previous thoughts, actions, and observations accumulate). For a ReAct-style agent with 5 steps:

- Step 1: 300 tokens context → ~500ms inference
- Step 3: 700 tokens context → ~600ms inference
- Step 5: 1100 tokens context → ~750ms inference
- Total: ~3 seconds just for the model to think

This is why simple tasks (1-2 tool calls) feel snappy on edge but complex tasks (4+ tool calls) feel painfully slow.

### Hybrid Edge-Cloud as the Practical Architecture

Neither pure edge nor pure cloud is the right answer:
- **Edge-only** handles ~40% of queries well but fails on complex reasoning
- **Cloud-only** handles everything but fails offline and adds 100-500ms per request
- **Hybrid** routes simple queries locally (fast, private) and complex queries to cloud (capable, but network-dependent)

The router — typically a lightweight classification pass on the edge model — determines the user experience. A 90% accurate router wastes ~5% of queries to unnecessary cloud calls (latency penalty for no quality gain) and handles ~5% of complex queries locally (quality penalty for no latency gain).

### Why Agent Evaluation Needs Different Metrics

Text generation benchmarks measure output quality in isolation. Agent evaluation must measure:

1. **Task completion**: Did the full multi-step interaction succeed end-to-end?
2. **Structured output compliance**: Did every tool call produce valid, parseable JSON?
3. **Error recovery**: When a step failed, did the agent retry, fallback, or hallucinate?
4. **E2E latency**: Total time from user query to actionable response (not just tokens/sec)
5. **Resource consumption**: Peak memory across the entire agent loop, not just per-inference

A model scoring 90% on text benchmarks can fail 40% of agentic tasks because structured output degrades first under quantization, and agents require structured output at every step. The compounding effect (95% per-step success = 77% over 5 steps) means that agent evaluation must report per-step metrics alongside end-to-end metrics to diagnose where the pipeline breaks.

## Running the Scripts

Each script is independently runnable with no dependencies beyond Python standard library and numpy:

```bash
python 06_agentic_eval/01_rag_memory_profile.py
python 06_agentic_eval/02_tool_calling_latency.py
python 06_agentic_eval/03_hybrid_edge_cloud.py  # generates PNG plots if matplotlib available
python 06_agentic_eval/04_agent_e2e_benchmark.py
```

## Connection to the Role

These scripts directly address the Qualcomm Senior AI/ML Performance Evaluation Engineer responsibilities:

- **Benchmarking agent behavior under edge constraints**: memory budgets, latency budgets, quantization impact
- **Identifying failure modes**: structured output compliance, multi-step coherence degradation, KV cache overflow
- **Evaluating optimization strategies**: KV cache quantization, hybrid routing, constrained decoding
- **Producing actionable reports**: feasibility matrices, decision boundaries, UX latency analysis
- **Bridging engineering and product**: translating hardware constraints into product capability decisions
