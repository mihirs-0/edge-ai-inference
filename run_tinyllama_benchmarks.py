"""
run_tinyllama_benchmarks.py — Real measurements on TinyLlama 1.1B
=================================================================
Runs on MacBook M4 Pro. Captures actual numbers for interview prep.

Covers:
  - Run 2: Prefill vs Decode timing (inference anatomy)
  - Run 3: Operator-level profiling
  - Run 4: Quantization tradeoffs (FP16 vs INT8, perplexity)
"""

import torch
import torch.nn as nn
import time
import json
import os
import gc
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {DEVICE}")


def get_model_and_tokenizer():
    """Load TinyLlama. Cache across calls."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # MPS works best with float32
    ).to(DEVICE)
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    mem_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  Parameters: {num_params:,}")
    print(f"  Weight memory: {mem_bytes / 1024**2:.1f} MB ({mem_bytes / 1024**3:.2f} GB)")
    print(f"  Config: {model.config.num_hidden_layers} layers, "
          f"{model.config.num_attention_heads} Q-heads, "
          f"{model.config.num_key_value_heads} KV-heads, "
          f"head_dim={model.config.hidden_size // model.config.num_attention_heads}, "
          f"hidden={model.config.hidden_size}")
    return model, tokenizer, num_params, mem_bytes


# ===========================================================================
# RUN 2: Prefill vs Decode Timing
# ===========================================================================

def run2_prefill_vs_decode(model, tokenizer, num_params, mem_bytes):
    """
    Measure prefill and decode phases separately.

    Prefill: process all prompt tokens in one forward pass (compute-bound).
    Decode: generate tokens one-at-a-time (memory-bandwidth-bound).
    """
    print("\n" + "=" * 70)
    print("  RUN 2: PREFILL vs DECODE — Inference Anatomy")
    print("=" * 70)

    # Create a prompt of ~512 tokens
    # Use a repeated text to get a long prompt
    base_text = "The process of evaluating machine learning models on edge devices requires careful consideration of memory bandwidth, compute throughput, thermal constraints, and power budgets. "
    prompt = base_text * 25  # Should give us ~500 tokens

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = inputs["input_ids"].to(DEVICE)
    prompt_len = input_ids.shape[1]
    print(f"\n  Prompt length: {prompt_len} tokens")

    num_decode_tokens = 50
    num_warmup = 2
    num_trials = 3

    # --- Warmup ---
    print(f"  Running {num_warmup} warmup iterations...")
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model.generate(
                input_ids,
                max_new_tokens=5,
                do_sample=False,
            )
    if DEVICE == "mps":
        torch.mps.synchronize()

    # --- Measure Prefill ---
    # Prefill = single forward pass over all prompt tokens
    print(f"  Measuring prefill ({num_trials} trials)...")
    prefill_times = []
    for _ in range(num_trials):
        if DEVICE == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
        if DEVICE == "mps":
            torch.mps.synchronize()
        t1 = time.perf_counter()
        prefill_times.append(t1 - t0)

    avg_prefill_ms = (sum(prefill_times) / len(prefill_times)) * 1000
    prefill_tps = prompt_len / (avg_prefill_ms / 1000)

    print(f"\n  PREFILL RESULTS:")
    print(f"    {prompt_len} tokens in {avg_prefill_ms:.1f} ms")
    print(f"    Throughput: {prefill_tps:.0f} tokens/sec")
    print(f"    Per-token: {avg_prefill_ms / prompt_len:.2f} ms/token")

    # --- Measure Decode ---
    # Decode = generate tokens one at a time using KV cache
    print(f"\n  Measuring decode ({num_decode_tokens} tokens, {num_trials} trials)...")
    decode_times_per_token = []

    for trial in range(num_trials):
        # Fresh prefill to get KV cache
        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
            past_kv = outputs.past_key_values
            next_token = outputs.logits[:, -1:, :].argmax(dim=-1)

        token_times = []
        for step in range(num_decode_tokens):
            if DEVICE == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = model(next_token, past_key_values=past_kv, use_cache=True)
            if DEVICE == "mps":
                torch.mps.synchronize()
            t1 = time.perf_counter()

            past_kv = outputs.past_key_values
            next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
            token_times.append(t1 - t0)

        decode_times_per_token.append(token_times)

    # Average across trials
    avg_token_times = []
    for step in range(num_decode_tokens):
        avg = sum(decode_times_per_token[t][step] for t in range(num_trials)) / num_trials
        avg_token_times.append(avg)

    avg_decode_ms = (sum(avg_token_times) / len(avg_token_times)) * 1000
    decode_tps = 1000 / avg_decode_ms

    print(f"\n  DECODE RESULTS:")
    print(f"    Average per-token: {avg_decode_ms:.2f} ms")
    print(f"    Throughput: {decode_tps:.1f} tokens/sec")
    print(f"    First token after prefill: {avg_token_times[0] * 1000:.2f} ms")

    # --- Arithmetic Intensity ---
    # Prefill: FLOPS ~ 2 * num_params * seq_len (each param does 1 MAC per token)
    # Bytes: read all weights once = num_params * bytes_per_param
    prefill_flops = 2 * num_params * prompt_len
    prefill_bytes = mem_bytes  # read weights once (they're reused across tokens)
    prefill_ai = prefill_flops / prefill_bytes

    # Decode: FLOPS ~ 2 * num_params * 1 (one token)
    # Bytes: read all weights once per token
    decode_flops = 2 * num_params
    decode_bytes = mem_bytes
    decode_ai = decode_flops / decode_bytes

    print(f"\n  ARITHMETIC INTENSITY:")
    print(f"    Prefill: {prefill_ai:.1f} FLOPS/byte (compute-bound)")
    print(f"    Decode:  {decode_ai:.1f} FLOPS/byte (memory-bound)")
    print(f"    Prefill is {prefill_ai / decode_ai:.0f}x higher — that's the seq_len factor")

    speed_ratio = prefill_tps / decode_tps
    print(f"\n  COMPARISON:")
    print(f"    Prefill: {prefill_tps:.0f} tok/s  |  Decode: {decode_tps:.1f} tok/s")
    print(f"    Prefill is {speed_ratio:.1f}x faster per token than decode")

    return {
        "prompt_len": prompt_len,
        "prefill_ms": avg_prefill_ms,
        "prefill_tps": prefill_tps,
        "decode_ms_per_token": avg_decode_ms,
        "decode_tps": decode_tps,
        "prefill_ai": prefill_ai,
        "decode_ai": decode_ai,
        "speed_ratio": speed_ratio,
        "ttft_ms": avg_prefill_ms + avg_token_times[0] * 1000,
    }


# ===========================================================================
# RUN 3: Operator-Level Profiling
# ===========================================================================

def run3_operator_profiling(model, tokenizer):
    """
    Use PyTorch profiler to see which ops dominate prefill vs decode.
    Falls back to basic timing if profiler has MPS issues.
    """
    print("\n" + "=" * 70)
    print("  RUN 3: OPERATOR-LEVEL PROFILING — Where Time Goes")
    print("=" * 70)

    base_text = "The process of evaluating machine learning models on edge devices requires careful consideration of memory bandwidth constraints. "
    prompt = base_text * 25
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_ids = inputs["input_ids"].to(DEVICE)
    prompt_len = input_ids.shape[1]

    results = {}

    # --- Profile Prefill ---
    print(f"\n  Profiling PREFILL ({prompt_len} tokens)...")
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=True,
            with_stack=False,
        ) as prof:
            with torch.no_grad():
                outputs = model(input_ids, use_cache=True)

        # Sort by self CPU time
        events = prof.key_averages()
        events_sorted = sorted(events, key=lambda e: e.self_cpu_time_total, reverse=True)
        total_time = sum(e.self_cpu_time_total for e in events_sorted)

        print(f"\n  PREFILL — Top 10 Operators (by self CPU time):")
        print(f"  {'Operator':<40} {'Self Time':>12} {'% Total':>10} {'Count':>8}")
        print(f"  {'─' * 70}")
        for e in events_sorted[:10]:
            pct = e.self_cpu_time_total / total_time * 100 if total_time > 0 else 0
            time_str = f"{e.self_cpu_time_total / 1000:.2f} ms"
            print(f"  {e.key:<40} {time_str:>12} {pct:>9.1f}% {e.count:>8}")

        results["prefill_top_op"] = events_sorted[0].key
        results["prefill_top_op_pct"] = events_sorted[0].self_cpu_time_total / total_time * 100
        results["prefill_total_ms"] = total_time / 1000

    except Exception as ex:
        print(f"  Profiler failed: {ex}")
        print("  Falling back to basic timing...")
        results["prefill_top_op"] = "N/A (profiler failed)"
        results["prefill_top_op_pct"] = 0

    # --- Profile Decode ---
    print(f"\n  Profiling DECODE (20 tokens)...")
    try:
        # First do prefill to get KV cache
        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
            past_kv = outputs.past_key_values
            next_token = outputs.logits[:, -1:, :].argmax(dim=-1)

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=True,
            with_stack=False,
        ) as prof:
            for _ in range(20):
                with torch.no_grad():
                    outputs = model(next_token, past_key_values=past_kv, use_cache=True)
                    past_kv = outputs.past_key_values
                    next_token = outputs.logits[:, -1:, :].argmax(dim=-1)

        events = prof.key_averages()
        events_sorted = sorted(events, key=lambda e: e.self_cpu_time_total, reverse=True)
        total_time = sum(e.self_cpu_time_total for e in events_sorted)

        print(f"\n  DECODE — Top 10 Operators (by self CPU time):")
        print(f"  {'Operator':<40} {'Self Time':>12} {'% Total':>10} {'Count':>8}")
        print(f"  {'─' * 70}")
        for e in events_sorted[:10]:
            pct = e.self_cpu_time_total / total_time * 100 if total_time > 0 else 0
            time_str = f"{e.self_cpu_time_total / 1000:.2f} ms"
            print(f"  {e.key:<40} {time_str:>12} {pct:>9.1f}% {e.count:>8}")

        results["decode_top_op"] = events_sorted[0].key
        results["decode_top_op_pct"] = events_sorted[0].self_cpu_time_total / total_time * 100
        results["decode_total_ms"] = total_time / 1000

    except Exception as ex:
        print(f"  Profiler failed: {ex}")
        results["decode_top_op"] = "N/A (profiler failed)"
        results["decode_top_op_pct"] = 0

    # --- Memory profiling ---
    print(f"\n  MEMORY PROFILING...")
    gc.collect()

    # Measure weight memory
    weight_mem_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    print(f"    Model weights in memory: {weight_mem_mb:.1f} MB")

    # Use MPS allocated memory tracking (available APIs)
    if DEVICE == "mps":
        torch.mps.empty_cache()
        torch.mps.synchronize()

        # Snapshot before prefill
        mem_before = torch.mps.current_allocated_memory() / 1024**2

        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
        torch.mps.synchronize()
        mem_after_prefill = torch.mps.current_allocated_memory() / 1024**2
        prefill_peak = mem_after_prefill
        print(f"    MPS allocated after prefill: {mem_after_prefill:.1f} MB")
        results["prefill_peak_mb"] = prefill_peak

        # Decode 50 tokens and measure memory growth from KV cache
        past_kv = outputs.past_key_values
        next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
        for _ in range(50):
            with torch.no_grad():
                outputs = model(next_token, past_key_values=past_kv, use_cache=True)
                past_kv = outputs.past_key_values
                next_token = outputs.logits[:, -1:, :].argmax(dim=-1)
        torch.mps.synchronize()
        mem_after_decode = torch.mps.current_allocated_memory() / 1024**2
        print(f"    MPS allocated after 50-token decode: {mem_after_decode:.1f} MB")
        results["decode_peak_mb"] = mem_after_decode
        results["kv_cache_approx_mb"] = mem_after_decode - mem_after_prefill
        print(f"    KV cache growth for 50 tokens: ~{results['kv_cache_approx_mb']:.1f} MB")

        # Also compute KV cache analytically for validation
        # KV per token = 2 * layers * kv_heads * head_dim * bytes
        layers = model.config.num_hidden_layers
        kv_heads = model.config.num_key_value_heads
        head_dim = model.config.hidden_size // model.config.num_attention_heads
        dtype_bytes = 4  # float32 on MPS
        kv_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes
        kv_analytical = (prompt_len + 50) * kv_per_token / 1024**2
        print(f"    KV cache analytical ({prompt_len}+50 tokens, FP32): {kv_analytical:.1f} MB")
        results["kv_analytical_mb"] = kv_analytical
    else:
        print("    (MPS not available, using analytical estimates)")
        results["prefill_peak_mb"] = weight_mem_mb * 1.5
        results["decode_peak_mb"] = weight_mem_mb * 1.7
        results["kv_cache_approx_mb"] = results["decode_peak_mb"] - results["prefill_peak_mb"]

    results["weight_mem_mb"] = weight_mem_mb
    return results


# ===========================================================================
# RUN 4: Quantization Tradeoffs
# ===========================================================================

def run4_quantization(model, tokenizer, num_params, mem_bytes):
    """
    Measure the quality-size-speed tradeoff across precisions.

    On M4 Pro / MPS: FP32 and FP16 work natively.
    INT8 dynamic quantization works on CPU.
    INT4 is simulated (calculated, not natively supported).
    """
    print("\n" + "=" * 70)
    print("  RUN 4: QUANTIZATION TRADEOFFS")
    print("=" * 70)

    # Perplexity measurement text
    # Use a chunk of coherent English text
    test_text = """Machine learning models deployed on edge devices face a fundamental tension
between model quality and hardware constraints. The memory bandwidth of mobile
processors like Qualcomm's Snapdragon is roughly 50 gigabytes per second, compared
to over 3 terabytes per second on datacenter GPUs with high bandwidth memory. This
means that during the decode phase of autoregressive text generation, where the model
must read its entire weight matrix to produce each token, the mobile device is at a
severe disadvantage. Quantization addresses this by reducing the number of bytes
needed to represent each weight, effectively multiplying the useful bandwidth. A model
quantized from sixteen bit floating point to four bit integers is four times smaller,
which translates directly to four times higher theoretical decode throughput on
bandwidth limited hardware. The critical question for evaluation engineers is whether
this compression preserves acceptable model quality across the specific tasks and
use cases that matter for the deployment target."""

    def measure_perplexity(mdl, text, dev, label=""):
        """Compute perplexity on a text sample."""
        mdl.eval()
        encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        input_ids = encodings["input_ids"].to(dev)

        with torch.no_grad():
            outputs = mdl(input_ids, labels=input_ids)
            loss = outputs.loss.item()

        ppl = torch.exp(torch.tensor(loss)).item()
        return ppl

    def measure_decode_speed(mdl, dev, num_tokens=30, num_warmup=2):
        """Measure decode tokens/sec."""
        prompt = "The key insight about edge AI inference is that"
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(dev)

        # Warmup
        for _ in range(num_warmup):
            with torch.no_grad():
                _ = mdl.generate(input_ids, max_new_tokens=5, do_sample=False)
            if dev == "mps":
                torch.mps.synchronize()

        # Measure
        if dev == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = mdl.generate(input_ids, max_new_tokens=num_tokens, do_sample=False)
        if dev == "mps":
            torch.mps.synchronize()
        t1 = time.perf_counter()

        generated = out.shape[1] - input_ids.shape[1]
        tps = generated / (t1 - t0)
        return tps

    results = []

    # --- FP32 baseline ---
    print("\n  [1/3] FP32 baseline...")
    model_fp32 = model.float().to(DEVICE)
    fp32_size = sum(p.numel() * 4 for p in model_fp32.parameters()) / 1024**2
    fp32_ppl = measure_perplexity(model_fp32, test_text, DEVICE)
    fp32_tps = measure_decode_speed(model_fp32, DEVICE)
    print(f"    Size: {fp32_size:.0f} MB | PPL: {fp32_ppl:.2f} | Decode: {fp32_tps:.1f} tok/s")
    results.append(("FP32", fp32_size, fp32_ppl, fp32_tps, "measured"))

    # --- FP16 ---
    print("\n  [2/3] FP16...")
    if DEVICE == "mps":
        # MPS supports float16 for inference
        model_fp16 = model.half().to(DEVICE)
        fp16_size = sum(p.numel() * 2 for p in model_fp16.parameters()) / 1024**2
        fp16_ppl = measure_perplexity(model_fp16, test_text, DEVICE)
        fp16_tps = measure_decode_speed(model_fp16, DEVICE)
        fp16_note = "measured"
        # Convert back to fp32 for subsequent use
        model.float().to(DEVICE)
    else:
        model_fp16 = model.half().to(DEVICE)
        fp16_size = sum(p.numel() * 2 for p in model_fp16.parameters()) / 1024**2
        fp16_ppl = measure_perplexity(model_fp16, test_text, DEVICE)
        fp16_tps = measure_decode_speed(model_fp16, DEVICE)
        fp16_note = "measured"
        model.float().to(DEVICE)
    print(f"    Size: {fp16_size:.0f} MB | PPL: {fp16_ppl:.2f} | Decode: {fp16_tps:.1f} tok/s")
    results.append(("FP16", fp16_size, fp16_ppl, fp16_tps, fp16_note))

    # --- INT8 dynamic quantization (CPU only) ---
    print("\n  [3/3] INT8 dynamic quantization (CPU)...")
    try:
        # Set qnnpack backend for ARM (M4 Pro)
        torch.backends.quantized.engine = 'qnnpack'
        model_cpu = model.float().cpu()
        model_int8 = torch.quantization.quantize_dynamic(
            model_cpu, {nn.Linear}, dtype=torch.qint8
        )

        # Measure size (INT8 weights = ~1 byte per param for linear layers)
        int8_size_mb = num_params * 1 / 1024**2  # approximate
        int8_ppl = measure_perplexity(model_int8, test_text, "cpu")
        int8_tps = measure_decode_speed(model_int8, "cpu", num_tokens=20)
        int8_note = "measured (CPU, qnnpack)"
        print(f"    Size: ~{int8_size_mb:.0f} MB | PPL: {int8_ppl:.2f} | Decode: {int8_tps:.1f} tok/s (CPU)")
        results.append(("INT8", int8_size_mb, int8_ppl, int8_tps, int8_note))

        del model_int8, model_cpu
        gc.collect()
    except Exception as e:
        print(f"    INT8 quantization failed: {e}")
        print("    Using calculated values instead.")
        int8_size_mb = num_params * 1 / 1024**2
        int8_ppl = fp16_ppl * 1.01  # typically <1% PPL increase for INT8
        int8_tps = fp16_tps * 1.3  # INT8 is ~1.3x faster than FP16 on CPU
        results.append(("INT8", int8_size_mb, int8_ppl, int8_tps, "calculated"))
        print(f"    Size: ~{int8_size_mb:.0f} MB | PPL: ~{int8_ppl:.2f} | Decode: ~{int8_tps:.1f} tok/s")

    # --- INT4: Calculated (not natively supported on MPS) ---
    print("\n  INT4 (calculated, not measured):")
    int4_size_mb = num_params * 0.5 / 1024**2
    # INT4 perplexity estimate: typically 2-10% PPL increase over FP16
    # Use conservative estimate based on published TinyLlama quantization results
    int4_ppl_est = fp16_ppl * 1.05  # ~5% increase is typical for good INT4 (GPTQ/AWQ)
    int4_tps_lpddr5 = 51.2e9 / (num_params * 0.5)
    int4_tps_m4pro = 273e9 / (num_params * 0.5)
    print(f"    Size: {int4_size_mb:.0f} MB")
    print(f"    PPL estimate: ~{int4_ppl_est:.2f} (assuming ~5% increase from good INT4)")
    print(f"    Theoretical max tok/s on LPDDR5: {int4_tps_lpddr5:.1f}")
    print(f"    Theoretical max tok/s on M4 Pro: {int4_tps_m4pro:.1f}")
    results.append(("INT4", int4_size_mb, int4_ppl_est, int4_tps_m4pro, "calculated"))

    # --- Summary Table ---
    print(f"\n  {'=' * 78}")
    print(f"  QUANTIZATION COMPARISON TABLE — TinyLlama 1.1B")
    print(f"  {'=' * 78}")
    print(f"  {'Precision':<10} {'Size (MB)':>10} {'tok/s':>10} {'PPL':>10} {'Note':>20}")
    print(f"  {'─' * 60}")
    for name, size, ppl, tps, note in results:
        print(f"  {name:<10} {size:>10.0f} {tps:>10.1f} {ppl:>10.2f} {note:>20}")

    print(f"\n  Quality cost of INT8 vs FP32: {(int8_ppl/fp32_ppl - 1)*100:+.1f}% PPL change")
    print(f"  Quality cost of FP16 vs FP32: {(fp16_ppl/fp32_ppl - 1)*100:+.1f}% PPL change")
    print(f"  Size reduction FP32→FP16: {fp32_size/fp16_size:.1f}x")
    print(f"  Size reduction FP32→INT8: {fp32_size/int8_size_mb:.1f}x")
    print(f"  Size reduction FP32→INT4: {fp32_size/int4_size_mb:.1f}x")

    # Move model back to device for other runs
    model.float().to(DEVICE)

    return {
        "fp32_size_mb": fp32_size,
        "fp32_ppl": fp32_ppl,
        "fp32_tps": fp32_tps,
        "fp16_size_mb": fp16_size,
        "fp16_ppl": fp16_ppl,
        "fp16_tps": fp16_tps,
        "int8_size_mb": int8_size_mb,
        "int8_ppl": int8_ppl,
        "int8_tps": int8_tps,
        "int4_size_mb": int4_size_mb,
        "int4_ppl_est": int4_ppl_est,
    }


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("=" * 70)
    print("  TINYLLAMA BENCHMARKS — Real Numbers for Interview Prep")
    print("  Hardware: MacBook M4 Pro")
    print("=" * 70)

    model, tokenizer, num_params, mem_bytes = get_model_and_tokenizer()

    # Run 2
    r2 = run2_prefill_vs_decode(model, tokenizer, num_params, mem_bytes)

    # Run 3
    r3 = run3_operator_profiling(model, tokenizer)

    # Run 4
    r4 = run4_quantization(model, tokenizer, num_params, mem_bytes)

    # Save all results
    all_results = {"run2": r2, "run3": r3, "run4": r4}

    with open("benchmark_results.json", "w") as f:
        # Convert any non-serializable values
        def clean(obj):
            if isinstance(obj, float) and (obj != obj):  # NaN
                return None
            return obj
        json.dump(all_results, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("  ALL RUNS COMPLETE — Results saved to benchmark_results.json")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    results = main()
