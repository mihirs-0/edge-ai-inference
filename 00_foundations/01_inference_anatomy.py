"""
01_inference_anatomy.py — The Two Phases of LLM Inference
=========================================================

WHY THIS FILE EXISTS:
    Every LLM inference call is secretly TWO very different workloads stitched
    together.  Understanding this split is the single most important insight
    for edge AI work, because each phase has a completely different bottleneck:

        1. PREFILL  (prompt processing)
           - All input tokens are processed IN PARALLEL through the transformer.
           - This is a giant batch-matmul — exactly like a training forward pass.
           - Bottleneck: compute (FLOPS).  We're multiplying big matrices.

        2. DECODE   (token generation)
           - We generate ONE new token at a time, autoregressively.
           - Each step reads the entire weight matrix but only produces ONE output
             vector (batch=1 matrix-vector product).
           - Bottleneck: memory bandwidth.  We must stream all parameters from
             DRAM just to produce a single token.

    As Patterson et al. put it:
        "Prefill is similar to training — it is compute bound.
         Decode is inherently sequential, making it memory bound."

    This script builds a tiny transformer from scratch, runs both phases with
    timing instrumentation, and prints the arithmetic intensity (FLOPS / bytes
    moved) for each phase to make the difference viscerally obvious.

HARDWARE CONTEXT (Qualcomm Snapdragon 8 Elite, for intuition):
    - NPU peak:  ~75 TOPS INT8
    - LPDDR5 BW: ~50 GB/s
    - Ridge point: 75e12 / 50e9 = 1500 ops/byte
    Anything below ~1500 ops/byte is memory-bound on this chip.
    Decode arithmetic intensity is typically 1-2 ops/byte.  That's 1000x below
    the ridge.  This is why bandwidth is king on edge.

Run:
    python 01_inference_anatomy.py
"""

import math
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. CONFIGURATION — deliberately tiny so this runs on any laptop CPU
# ---------------------------------------------------------------------------
@dataclass
class TinyTransformerConfig:
    """
    WHY these numbers:
    - vocab_size=512:   small vocabulary, just enough to demonstrate token
      embeddings without blowing up memory.
    - d_model=128:      keeps weight matrices small (~128x128) so the script
      finishes in seconds, but large enough that matmul dominates over overhead.
    - n_heads=4:        standard multi-head attention with head_dim=32.
    - n_layers=2:       two transformer blocks — enough to see stacking effects
      without waiting forever.
    - max_seq_len=256:  modest context window for demonstration.
    """
    vocab_size: int = 512
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    max_seq_len: int = 256
    head_dim: int = field(init=False)

    def __post_init__(self):
        self.head_dim = self.d_model // self.n_heads


# ---------------------------------------------------------------------------
# 2. BUILDING BLOCKS — every layer is explicit so we can count FLOPS
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Standard multi-head causal self-attention.

    WHY we implement this from scratch instead of using nn.MultiheadAttention:
    We need to explicitly manage a KV cache to demonstrate the prefill/decode
    split.  During prefill we fill the cache; during decode we append to it.
    """

    def __init__(self, config: TinyTransformerConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model

        # WHY combined QKV projection: one big matmul is more efficient than
        # three small ones.  On hardware with tensor cores / NPU, this
        # maximizes arithmetic intensity per memory load.
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,                       # (batch, seq_len, d_model)
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape

        # --- Project Q, K, V ---
        # This is a (B*T, d_model) x (d_model, 3*d_model) matmul.
        # During PREFILL: T = prompt_length (many tokens) → big matmul → compute-bound.
        # During DECODE:  T = 1 (single token)            → tiny matmul → memory-bound
        #   because we still load the full (d_model x 3*d_model) weight matrix.
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head attention
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # --- KV Cache logic ---
        # WHY a KV cache:  During decode, we don't want to recompute K and V
        # for ALL previous tokens.  We cache them.  This trades memory for
        # compute — a critical tradeoff on bandwidth-limited edge devices.
        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            k = torch.cat([cached_k, k], dim=2)  # append new K to cache
            v = torch.cat([cached_v, v], dim=2)
        new_kv_cache = (k, v)

        # --- Attention scores ---
        # (B, H, T_q, D) @ (B, H, D, T_kv) → (B, H, T_q, T_kv)
        # During prefill: T_q = T_kv = prompt_len → O(T^2 * D) FLOPS
        # During decode:  T_q = 1, T_kv = seq_so_far → O(T_kv * D) FLOPS
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Causal mask: prevent attending to future tokens
        T_kv = k.shape[2]
        # Build a causal mask that works for both prefill (T_q > 1) and decode (T_q = 1)
        causal_mask = torch.triu(
            torch.ones(T, T_kv, device=x.device, dtype=torch.bool),
            diagonal=T_kv - T + 1,
        )
        attn_scores = attn_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)

        # --- Weighted sum ---
        # (B, H, T_q, T_kv) @ (B, H, T_kv, D) → (B, H, T_q, D)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # --- Output projection ---
        out = self.out_proj(out)
        return out, new_kv_cache


class FeedForward(nn.Module):
    """
    Standard transformer feed-forward network (FFN).

    WHY 4x expansion:  The FFN typically has an inner dimension of 4 * d_model.
    This is where most of the parameters live in a transformer, and therefore
    where most of the memory bandwidth goes during decode.
    """

    def __init__(self, config: TinyTransformerConfig):
        super().__init__()
        inner_dim = 4 * config.d_model
        self.fc1 = nn.Linear(config.d_model, inner_dim, bias=False)
        self.fc2 = nn.Linear(inner_dim, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fc1: (B*T, d_model) x (d_model, 4*d_model) — big matmul
        # fc2: (B*T, 4*d_model) x (4*d_model, d_model) — big matmul
        # During decode (T=1), these degenerate to matrix-VECTOR products,
        # but we still load the full weight matrices from memory.
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """One transformer layer: attention + FFN with pre-norm (GPT-2 style)."""

    def __init__(self, config: TinyTransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Pre-norm → attention → residual
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        # Pre-norm → FFN → residual
        x = x + self.ffn(self.ln2(x))
        return x, new_cache


# ---------------------------------------------------------------------------
# 3. FULL MODEL
# ---------------------------------------------------------------------------

class TinyTransformer(nn.Module):
    """
    A minimal GPT-style transformer for demonstrating inference phases.

    WHY from scratch:  Using HuggingFace would hide the details.  We want to
    see every matmul, every cache append, every byte moved — because on edge
    hardware, every one of these matters.
    """

    def __init__(self, config: TinyTransformerConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.ln_final = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def count_parameter_bytes(self, dtype_bytes: int = 4) -> int:
        """Total bytes for all parameters at the given precision."""
        return self.count_parameters() * dtype_bytes

    # -------------------------------------------------------------------
    # PREFILL:  Process the entire prompt at once.
    # This is a PARALLEL operation — all tokens go through the model
    # simultaneously.  The big matmuls are compute-bound.
    # -------------------------------------------------------------------
    def prefill(
        self, input_ids: torch.Tensor  # (batch, prompt_len)
    ) -> Tuple[torch.Tensor, list]:
        """
        Prefill phase: process all prompt tokens in one forward pass.

        Returns:
            logits:   (batch, prompt_len, vocab_size)
            kv_cache: list of (K, V) tensors per layer, to be used in decode.
        """
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)

        # Embedding lookup — trivial cost, but we note it for completeness
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        # Forward through all layers, building the KV cache from scratch
        kv_caches = []
        for layer in self.layers:
            x, cache = layer(x, kv_cache=None)  # No prior cache during prefill
            kv_caches.append(cache)

        x = self.ln_final(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits, kv_caches

    # -------------------------------------------------------------------
    # DECODE:  Generate ONE new token, using cached K/V from prior steps.
    # This is a SEQUENTIAL operation — we must complete this step before
    # starting the next one.  The tiny matmuls are memory-bound.
    # -------------------------------------------------------------------
    def decode_step(
        self,
        new_token: torch.Tensor,          # (batch, 1) — a SINGLE token
        kv_caches: list,                    # list of (K, V) per layer
        position: int,                      # position index for positional embedding
    ) -> Tuple[torch.Tensor, list]:
        """
        Decode phase: generate the next token using the cached KV state.

        WHY this is memory-bound:
            We pass a (batch=1, seq_len=1) input through the model.  Each
            linear layer does a matrix-VECTOR product:  (d_model, d_model) @ (d_model, 1).
            The weight matrix has d_model^2 elements (each 4 bytes in FP32).
            The compute is 2 * d_model^2 FLOPS.
            Arithmetic intensity = 2 * d_model^2 / (4 * d_model^2) = 0.5 FLOPS/byte.
            That's DEEP in the memory-bound regime on any platform.

        Returns:
            logits:       (batch, 1, vocab_size)
            new_kv_caches: updated KV caches with the new token appended.
        """
        B = new_token.shape[0]
        pos = torch.tensor([position], device=new_token.device).unsqueeze(0)

        x = self.token_emb(new_token) + self.pos_emb(pos)

        new_kv_caches = []
        for i, layer in enumerate(self.layers):
            x, new_cache = layer(x, kv_cache=kv_caches[i])
            new_kv_caches.append(new_cache)

        x = self.ln_final(x)
        logits = self.lm_head(x)
        return logits, new_kv_caches


# ---------------------------------------------------------------------------
# 4. FLOPS ESTIMATION — first-principles counting
# ---------------------------------------------------------------------------

def estimate_prefill_flops(config: TinyTransformerConfig, seq_len: int) -> int:
    """
    Estimate total FLOPS for prefill (all prompt tokens, one pass).

    WHY we count FLOPS manually:
        Profilers give wall-clock time, but to understand WHETHER we're
        compute-bound or memory-bound, we need to compare FLOPS to bytes
        moved.  This ratio (arithmetic intensity) tells us which regime
        we're in on the roofline model.

    For a linear layer: output = input @ weight^T
        Input shape:  (B * T, in_features)
        Weight shape: (out_features, in_features)
        FLOPS:        2 * B * T * in_features * out_features
        (the factor of 2 counts both multiply and add in the MAC)
    """
    d = config.d_model
    n_layers = config.n_layers
    B = 1  # batch size
    T = seq_len

    flops = 0

    for _ in range(n_layers):
        # QKV projection: (B*T, d) @ (d, 3d) → 2 * B * T * d * 3d
        flops += 2 * B * T * d * (3 * d)

        # Attention scores: (B*H, T, hd) @ (B*H, hd, T) → 2 * B * H * T * T * hd
        # which simplifies to 2 * B * T^2 * d  (since H * hd = d)
        flops += 2 * B * (T ** 2) * d

        # Attention weighted sum: (B*H, T, T) @ (B*H, T, hd) → 2 * B * T^2 * d
        flops += 2 * B * (T ** 2) * d

        # Output projection: (B*T, d) @ (d, d) → 2 * B * T * d^2
        flops += 2 * B * T * d * d

        # FFN layer 1: (B*T, d) @ (d, 4d) → 2 * B * T * d * 4d
        flops += 2 * B * T * d * (4 * d)

        # FFN layer 2: (B*T, 4d) @ (4d, d) → 2 * B * T * 4d * d
        flops += 2 * B * T * (4 * d) * d

    # LM head: (B*T, d) @ (d, vocab) → 2 * B * T * d * vocab
    flops += 2 * B * T * d * config.vocab_size

    return flops


def estimate_decode_flops(config: TinyTransformerConfig, seq_pos: int) -> int:
    """
    Estimate FLOPS for a SINGLE decode step (generating one token).

    WHY this is so much lower per step:
        T = 1 for the new token, so all the linear layers become matrix-vector
        products.  The only thing that scales with sequence length is the
        attention score computation (we attend to all cached keys).
    """
    d = config.d_model
    n_layers = config.n_layers
    B = 1
    T_new = 1       # we process ONE token
    T_kv = seq_pos  # we attend to this many cached tokens

    flops = 0

    for _ in range(n_layers):
        # QKV projection: matrix-vector → 2 * d * 3d
        flops += 2 * B * T_new * d * (3 * d)

        # Attention: q (1, hd) @ k^T (hd, T_kv) → 2 * B * T_kv * d
        flops += 2 * B * T_new * T_kv * d

        # Weighted sum: (1, T_kv) @ v (T_kv, hd) → 2 * B * T_kv * d
        flops += 2 * B * T_new * T_kv * d

        # Output projection: 2 * d * d
        flops += 2 * B * T_new * d * d

        # FFN: 2 * d * 4d + 2 * 4d * d = 16 * d^2
        flops += 2 * B * T_new * d * (4 * d)
        flops += 2 * B * T_new * (4 * d) * d

    # LM head: 2 * d * vocab
    flops += 2 * B * T_new * d * config.vocab_size

    return flops


def estimate_bytes_moved(config: TinyTransformerConfig, dtype_bytes: int = 4) -> int:
    """
    Estimate bytes that must be read from memory to do one full pass.

    WHY this matters:
        During decode, arithmetic intensity ≈ FLOPS / bytes_moved.
        If this ratio is below the hardware's ridge point (peak_FLOPS / peak_BW),
        then we are MEMORY-BOUND: adding more compute won't help.

    For decode, we must read essentially ALL model weights once per token:
        - The activations are tiny (batch=1, seq=1)
        - The weights dominate memory traffic
    """
    total_params = 0
    d = config.d_model

    for _ in range(config.n_layers):
        total_params += d * (3 * d)   # QKV projection
        total_params += d * d          # output projection
        total_params += d * (4 * d)    # FFN fc1
        total_params += (4 * d) * d    # FFN fc2
        total_params += 2 * d          # LayerNorm (2 per layer: ln1, ln2)

    total_params += config.vocab_size * d   # token embedding
    total_params += config.max_seq_len * d  # positional embedding
    total_params += d                        # final layer norm
    total_params += d * config.vocab_size    # lm_head

    return total_params * dtype_bytes


# ---------------------------------------------------------------------------
# 5. MAIN — Run both phases, instrument, and explain
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("   INFERENCE ANATOMY: Prefill vs. Decode in a Tiny Transformer")
    print("=" * 72)
    print()
    print("We build a minimal GPT-style transformer and run inference in two")
    print("explicit phases to reveal their fundamentally different bottlenecks.")
    print()

    # --- Build model ---
    config = TinyTransformerConfig()
    model = TinyTransformer(config)
    model.eval()

    n_params = model.count_parameters()
    param_bytes = model.count_parameter_bytes(dtype_bytes=4)  # FP32

    print(f"Model config:")
    print(f"  Layers:     {config.n_layers}")
    print(f"  d_model:    {config.d_model}")
    print(f"  Heads:      {config.n_heads} (head_dim={config.head_dim})")
    print(f"  Vocab:      {config.vocab_size}")
    print(f"  Parameters: {n_params:,} ({param_bytes / 1e6:.2f} MB in FP32)")
    print()

    # --- Prepare input ---
    prompt_len = 64
    decode_tokens = 32
    input_ids = torch.randint(0, config.vocab_size, (1, prompt_len))

    print("-" * 72)
    print(f"PHASE 1: PREFILL — processing {prompt_len} prompt tokens in parallel")
    print("-" * 72)
    print()
    print("During prefill, we do a SINGLE forward pass over all prompt tokens.")
    print("The matmuls are (batch * seq_len, d_model) x (d_model, out_dim).")
    print(f"With seq_len={prompt_len}, these are respectably-sized matrix multiplies.")
    print("This is COMPUTE-BOUND: FLOPS matter here.")
    print()

    # Run prefill with timing
    # WHY we use torch.no_grad(): we're doing inference, no gradients needed.
    # This halves memory usage and speeds things up.
    with torch.no_grad():
        t0 = time.perf_counter()
        logits, kv_caches = model.prefill(input_ids)
        t1 = time.perf_counter()

    prefill_time = t1 - t0
    prefill_flops = estimate_prefill_flops(config, prompt_len)
    prefill_bytes = estimate_bytes_moved(config, dtype_bytes=4)
    prefill_ai = prefill_flops / prefill_bytes  # arithmetic intensity

    print(f"  Time:                {prefill_time * 1000:.2f} ms")
    print(f"  Estimated FLOPS:     {prefill_flops:,}")
    print(f"  Bytes moved (weights): {prefill_bytes:,} ({prefill_bytes / 1e6:.2f} MB)")
    print(f"  Arithmetic Intensity:  {prefill_ai:.1f} FLOPS/byte")
    print(f"  Throughput:          {prompt_len / prefill_time:.0f} tokens/sec")
    print()
    print(f"  >> AI = {prefill_ai:.1f} FLOPS/byte. With seq_len={prompt_len},")
    print(f"     we amortize weight loading across {prompt_len} tokens.")
    print(f"     This is why prefill resembles TRAINING: large parallel matmuls.")
    print()

    # --- Decode phase ---
    print("-" * 72)
    print(f"PHASE 2: DECODE — generating {decode_tokens} tokens one at a time")
    print("-" * 72)
    print()
    print("During decode, we generate ONE token per step.  Each step does a")
    print("matrix-VECTOR product: we read the ENTIRE weight matrix to produce")
    print("a single output vector.  This is MEMORY-BOUND: bandwidth matters.")
    print()

    # Greedy decode with timing
    generated = []
    decode_times = []
    total_decode_flops = 0

    with torch.no_grad():
        # Start from the last token's logits
        next_token = logits[:, -1:, :].argmax(dim=-1)  # (1, 1)
        current_pos = prompt_len

        for step in range(decode_tokens):
            t0 = time.perf_counter()
            logits, kv_caches = model.decode_step(next_token, kv_caches, current_pos)
            t1 = time.perf_counter()

            decode_times.append(t1 - t0)
            total_decode_flops += estimate_decode_flops(config, current_pos + 1)

            next_token = logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_token.item())
            current_pos += 1

    total_decode_time = sum(decode_times)
    avg_decode_time = total_decode_time / decode_tokens
    decode_bytes = estimate_bytes_moved(config, dtype_bytes=4)
    # For decode, arithmetic intensity per step: flops_per_step / bytes_per_step
    single_step_flops = estimate_decode_flops(config, prompt_len + decode_tokens // 2)
    decode_ai = single_step_flops / decode_bytes

    print(f"  Total time:          {total_decode_time * 1000:.2f} ms")
    print(f"  Avg per token:       {avg_decode_time * 1000:.2f} ms")
    print(f"  Throughput:          {decode_tokens / total_decode_time:.0f} tokens/sec")
    print(f"  Estimated FLOPS/step:{single_step_flops:,}")
    print(f"  Bytes moved/step:    {decode_bytes:,} ({decode_bytes / 1e6:.2f} MB)")
    print(f"  Arithmetic Intensity:{decode_ai:.2f} FLOPS/byte")
    print()
    print(f"  >> AI = {decode_ai:.2f} FLOPS/byte.  With batch=1 and seq_len=1,")
    print(f"     we load the full weight matrix for EACH token but only do one")
    print(f"     vector multiply.  This is firmly MEMORY-BOUND on any hardware.")
    print()

    # --- Summary comparison ---
    print("=" * 72)
    print("   SUMMARY: The Fundamental Asymmetry")
    print("=" * 72)
    print()
    print(f"  {'Metric':<30} {'Prefill':>15} {'Decode':>15}")
    print(f"  {'-'*30} {'-'*15} {'-'*15}")
    print(f"  {'Tokens processed':<30} {prompt_len:>15} {1:>15}")
    print(f"  {'Arithmetic Intensity':<30} {prefill_ai:>14.1f}x {decode_ai:>14.2f}x")
    print(f"  {'Bottleneck':<30} {'COMPUTE':>15} {'MEMORY BW':>15}")
    print(f"  {'Throughput (tok/s)':<30} {prompt_len / prefill_time:>15.0f} {decode_tokens / total_decode_time:>15.0f}")
    print()

    ratio = prefill_ai / decode_ai
    print(f"  Prefill arithmetic intensity is {ratio:.0f}x higher than decode.")
    print()
    print("  KEY INSIGHT (Patterson et al.):")
    print("  'Prefill is similar to training — it is compute bound.")
    print("   Decode is inherently sequential, making it memory bound.'")
    print()
    print("  EDGE IMPLICATION:")
    print("  On Qualcomm Snapdragon (50 GB/s LPDDR5, ~75 TOPS INT8):")
    print("    - Ridge point = 75e12 / 50e9 = 1,500 ops/byte")
    print(f"    - Decode AI = {decode_ai:.2f} ops/byte → ~{decode_ai / 1500 * 100:.2f}% of ridge")
    print("    - Decode is >1000x below the compute ridge!")
    print("    - This means: adding more NPU TOPS won't help decode.")
    print("    - The ONLY way to speed up decode is to:")
    print("      1. Reduce bytes moved (quantization: FP16 → INT8 → INT4)")
    print("      2. Reduce parameters read (pruning, smaller models)")
    print("      3. Increase effective bandwidth (operator fusion, caching)")
    print()
    print("  This is why Qualcomm's edge AI strategy revolves around")
    print("  quantization and memory efficiency — not raw FLOPS.")
    print()


if __name__ == "__main__":
    main()
