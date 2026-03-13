"""
KV Cache Compression — Practical Techniques for Edge Deployment
===============================================================

WHY THIS FILE EXISTS:
    Scripts 01 and 02 showed the problem: KV cache grows linearly with
    context length and quickly overflows mobile device memory.  This script
    implements the SOLUTIONS — the actual attention mechanism variants that
    production edge models use to compress or limit the KV cache.

    "These aren't academic exercises — production edge models MUST use
    at least one of these."

TECHNIQUES IMPLEMENTED:
    1. Multi-Head Attention (MHA) — baseline, full KV cache
    2. Grouped-Query Attention (GQA) — fewer KV heads, shared across query groups
    3. Multi-Query Attention (MQA) — single KV head, maximum compression
    4. Sliding Window Attention — fixed memory regardless of context length
    5. Token Eviction — keep first + last + highest-attention tokens

    We build a small transformer and ACTUALLY RUN each variant, measuring
    both output quality (approximated via reconstruction error) and memory.

ARCHITECTURAL INSIGHT:
    GQA is the industry standard for a reason — it's the best quality/memory
    tradeoff.  Llama 3 uses GQA-8.  Gemma uses MQA.  Mistral uses sliding
    window.  Understanding these variants is essential for evaluating which
    models are deployable on a given device.

Usage:
    python 03_kv_cache_compression.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import time
import math
import numpy as np

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class AttentionConfig:
    """Configuration for a single attention experiment."""
    name: str
    num_q_heads: int        # number of query heads
    num_kv_heads: int       # number of KV heads (< num_q_heads for GQA/MQA)
    head_dim: int
    num_layers: int
    hidden_dim: int         # model hidden dimension
    seq_len: int            # sequence length for testing
    window_size: Optional[int] = None   # for sliding window attention
    eviction_budget: Optional[int] = None  # for token eviction (max cached tokens)


# WHY these dimensions: Small enough to run on CPU in seconds, but large
# enough that the KV cache compression effects are measurable and meaningful.
# The ratios (num_q_heads / num_kv_heads) match real production models.
BASE_HIDDEN_DIM: int = 256
BASE_HEAD_DIM: int = 64
BASE_NUM_LAYERS: int = 4
BASE_SEQ_LEN: int = 512
BATCH_SIZE: int = 2    # >1 to verify batching works correctly


# =============================================================================
# Attention Implementations
# =============================================================================

class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention (MHA) — THE BASELINE.

    WHY start here: MHA is the original transformer attention.  Every query
    head has its own dedicated key and value head.  This gives the best
    quality but the largest KV cache.

    KV cache size: 2 * num_layers * num_heads * head_dim * seq_len * bytes
    """

    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_dim = hidden_dim

        # Separate projections for Q, K, V
        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)

        self.scale = head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,                              # [B, T, D]
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Append to KV cache if provided
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        new_cache = (k, v)

        # Standard scaled dot-product attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Causal mask — each position can only attend to itself and earlier
        S = k.size(2)
        causal_mask = torch.triu(torch.ones(T, S, device=x.device), diagonal=S - T + 1).bool()
        attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.o_proj(attn_output)

        return output, new_cache, attn_weights


class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (GQA) — THE PRODUCTION STANDARD.

    WHY GQA matters: Instead of giving each query head its own KV head,
    multiple query heads SHARE a single KV head.  With 8 query heads and
    2 KV heads, each KV head serves 4 query heads.

    KV cache reduction: num_kv_heads / num_q_heads
    Llama 3 (8B): 8 KV heads / 32 Q heads = 4x reduction

    The key insight: the K and V representations are more redundant across
    heads than the Q representations.  Sharing KV heads loses less quality
    than you'd expect.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()
        assert num_q_heads % num_kv_heads == 0, \
            "num_q_heads must be divisible by num_kv_heads for GQA"

        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_q_heads // num_kv_heads  # queries per KV head
        self.head_dim = head_dim

        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False)
        # KEY DIFFERENCE: K and V projections are SMALLER
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False)

        self.scale = head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        new_cache = (k, v)

        # CRITICAL STEP: Expand KV heads to match query heads
        # This is where the memory savings happen — we store fewer KV heads
        # but expand them for the attention computation.
        # The expansion is a view operation (no memory copy during forward pass).
        k_expanded = k.unsqueeze(2).expand(B, self.num_kv_heads, self.num_groups, -1, self.head_dim)
        k_expanded = k_expanded.reshape(B, self.num_q_heads, -1, self.head_dim)
        v_expanded = v.unsqueeze(2).expand(B, self.num_kv_heads, self.num_groups, -1, self.head_dim)
        v_expanded = v_expanded.reshape(B, self.num_q_heads, -1, self.head_dim)

        attn_weights = torch.matmul(q, k_expanded.transpose(-2, -1)) * self.scale

        S = k_expanded.size(2)
        causal_mask = torch.triu(torch.ones(T, S, device=x.device), diagonal=S - T + 1).bool()
        attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v_expanded)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.o_proj(attn_output)

        return output, new_cache, attn_weights


class MultiQueryAttention(nn.Module):
    """
    Multi-Query Attention (MQA) — MAXIMUM KV CACHE COMPRESSION.

    WHY MQA is interesting: It takes GQA to the extreme — a SINGLE KV head
    shared across ALL query heads.  This gives the maximum possible KV cache
    reduction (num_q_heads x smaller).

    Used by: Gemma, PaLM, Falcon, StarCoder

    The tradeoff: some quality loss compared to GQA, especially on tasks
    requiring fine-grained multi-hop reasoning.  But on edge devices where
    memory is the binding constraint, MQA can mean the difference between
    "runs" and "doesn't run."
    """

    def __init__(self, hidden_dim: int, num_q_heads: int, head_dim: int):
        super().__init__()
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False)
        # SINGLE K and V projection — this is the MQA innovation
        self.k_proj = nn.Linear(hidden_dim, head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False)

        self.scale = head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.num_q_heads, self.head_dim).transpose(1, 2)
        # K and V have only 1 head
        k = self.k_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        new_cache = (k, v)

        # Expand single KV head to all query heads
        k_expanded = k.expand(B, self.num_q_heads, -1, self.head_dim)
        v_expanded = v.expand(B, self.num_q_heads, -1, self.head_dim)

        attn_weights = torch.matmul(q, k_expanded.transpose(-2, -1)) * self.scale

        S = k_expanded.size(2)
        causal_mask = torch.triu(torch.ones(T, S, device=x.device), diagonal=S - T + 1).bool()
        attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v_expanded)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.o_proj(attn_output)

        return output, new_cache, attn_weights


class SlidingWindowAttention(nn.Module):
    """
    Sliding Window Attention — FIXED MEMORY REGARDLESS OF CONTEXT.

    WHY sliding window is revolutionary for edge: Standard attention's
    KV cache grows linearly with context.  Sliding window CAPS the cache
    at window_size tokens.  A 1024-token window uses the same memory
    whether the total context is 2K or 200K.

    Used by: Mistral 7B (4096 window), Gemma 2 (alternating layers)

    The tradeoff: tokens outside the window are FORGOTTEN.  The model can
    only attend to the most recent window_size tokens.  For many tasks
    (chat, code completion), this is fine.  For tasks requiring access to
    information mentioned 10K tokens ago (some RAG, long-document QA),
    it causes quality loss.

    ON EDGE: This is the most powerful technique because it converts a
    linear memory problem into a constant memory problem.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        head_dim: int,
        window_size: int,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.window_size = window_size

        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)

        self.scale = head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        # EVICT old tokens beyond the window — this is where the magic happens.
        # The cache never grows beyond window_size tokens.
        if k.size(2) > self.window_size:
            k = k[:, :, -self.window_size:, :]
            v = v[:, :, -self.window_size:, :]

        new_cache = (k, v)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        S = k.size(2)
        causal_mask = torch.triu(torch.ones(T, S, device=x.device), diagonal=S - T + 1).bool()
        attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.o_proj(attn_output)

        return output, new_cache, attn_weights


class EvictionAttention(nn.Module):
    """
    Token Eviction Attention — APPROXIMATE FULL CONTEXT.

    WHY token eviction: Sliding window forgets everything outside the window.
    Token eviction is smarter — it keeps the MOST IMPORTANT tokens:
    - First K tokens (system prompt, instructions — always important)
    - Last K tokens (recent context — locally relevant)
    - Top-K highest-attention tokens (information the model actually uses)

    This approximates full attention at a fraction of the memory cost.
    The insight: most attention mass is concentrated on a small subset of
    tokens.  Evicting low-attention tokens loses little information.

    Used by: H2O (Heavy-Hitter Oracle), StreamingLLM, Scissorhands
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        head_dim: int,
        budget: int,           # max tokens to keep in cache
        keep_first: int = 16,  # always keep first N tokens
        keep_last: int = 64,   # always keep last N tokens
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.budget = budget
        self.keep_first = keep_first
        self.keep_last = keep_last

        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)

        self.scale = head_dim ** -0.5
        # Track cumulative attention scores for importance-based eviction
        self.cumulative_attn: Optional[torch.Tensor] = None

    def _evict(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evict tokens that received the least attention.

        Strategy: Keep first tokens + last tokens + highest-attention tokens.
        This covers:
        - Attention sinks (first tokens always receive high attention)
        - Recent context (last tokens are locally relevant)
        - Heavy hitters (tokens the model actively uses)
        """
        S = k.size(2)

        if S <= self.budget:
            return k, v

        # Sum attention across heads and query positions for each key position
        # attn_scores: [B, H, T, S] — sum over query dimension (dim=2) and heads (dim=1)
        importance = attn_scores.sum(dim=2).sum(dim=1)  # [B, S]

        # Determine which tokens to keep
        B = k.size(0)
        keep_indices_list = []

        for b in range(B):
            # Always keep first and last tokens
            first_set = set(range(min(self.keep_first, S)))
            last_set = set(range(max(0, S - self.keep_last), S))
            protected = first_set | last_set

            # Number of additional tokens to keep based on importance
            remaining_budget = max(0, self.budget - len(protected))

            # Get importance scores for non-protected tokens
            candidates = [i for i in range(S) if i not in protected]

            if remaining_budget > 0 and len(candidates) > 0:
                candidate_scores = importance[b, candidates]
                _, top_indices = candidate_scores.topk(
                    min(remaining_budget, len(candidates))
                )
                important_tokens = {candidates[i] for i in top_indices.tolist()}
            else:
                important_tokens = set()

            keep = sorted(protected | important_tokens)
            keep_indices_list.append(keep)

        # Use the first batch item's indices for simplicity
        # (in production, you'd handle per-batch eviction)
        keep_idx = torch.tensor(keep_indices_list[0], device=k.device)

        k_evicted = k[:, :, keep_idx, :]
        v_evicted = v[:, :, keep_idx, :]

        return k_evicted, v_evicted

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        # Compute attention FIRST, then evict based on scores
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        S = k.size(2)
        causal_mask = torch.triu(torch.ones(T, S, device=x.device), diagonal=S - T + 1).bool()
        attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)

        # NOW evict low-importance tokens from the cache for NEXT step
        k_evicted, v_evicted = self._evict(k, v, attn_weights)
        new_cache = (k_evicted, v_evicted)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.o_proj(attn_output)

        return output, new_cache, attn_weights


# =============================================================================
# Mini Transformer Block — wraps any attention variant
# =============================================================================

class TransformerBlock(nn.Module):
    """
    A single transformer block with configurable attention mechanism.

    WHY a full block (not just attention): We need the FFN and layer norms
    to make the output quality comparisons meaningful.  Attention-only
    comparisons can be misleading because the FFN compensates for some
    attention approximation errors.
    """

    def __init__(self, hidden_dim: int, attention: nn.Module):
        super().__init__()
        self.attention = attention
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Pre-norm architecture (standard in modern transformers)
        normed = self.norm1(x)
        attn_out, new_cache, _ = self.attention(normed, kv_cache)
        x = x + attn_out

        normed = self.norm2(x)
        ffn_out = self.ffn(normed)
        x = x + ffn_out

        return x, new_cache


class MiniTransformer(nn.Module):
    """
    Small transformer stack for benchmarking attention variants.

    WHY not use a real model: We need to control the attention mechanism
    precisely and measure its isolated impact.  A real model has too many
    confounding factors (different training, different architectures).
    By using identical weights everywhere EXCEPT the attention mechanism,
    we isolate the effect of KV cache compression.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        attention_factory,  # callable that creates attention modules
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(hidden_dim, attention_factory())
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        new_caches = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = layer(x, cache)
            new_caches.append(new_cache)

        x = self.norm(x)
        return x, new_caches


# =============================================================================
# Experiment Runner
# =============================================================================

@dataclass
class ExperimentResult:
    """Results from running one attention variant."""
    name: str
    cache_memory_kb: float       # total KV cache size in KB
    output_norm: float           # L2 norm of output (sanity check)
    output_cosine_sim: float     # cosine similarity to MHA baseline
    forward_time_ms: float       # wall-clock forward pass time
    cache_ratio: float           # cache size relative to MHA baseline
    num_cached_tokens: int       # actual tokens in cache


def measure_kv_cache_size(
    caches: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[float, int]:
    """
    Measure total KV cache memory in KB and count cached tokens.

    WHY measure directly: The formula gives theoretical size, but the actual
    tensor sizes after eviction/windowing may differ.  We measure what's
    actually allocated.
    """
    total_bytes = 0
    num_tokens = 0
    for k, v in caches:
        total_bytes += k.nelement() * k.element_size()
        total_bytes += v.nelement() * v.element_size()
        num_tokens = k.size(2)  # sequence dimension
    return total_bytes / 1024, num_tokens


def run_experiment(
    name: str,
    model: MiniTransformer,
    x: torch.Tensor,
    baseline_output: Optional[torch.Tensor] = None,
) -> ExperimentResult:
    """
    Run a single attention variant experiment.

    We measure:
    1. KV cache memory after processing the full sequence
    2. Output quality (cosine similarity to MHA baseline)
    3. Forward pass time
    """
    model.eval()
    with torch.no_grad():
        start_time = time.perf_counter()
        output, caches = model(x)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

    cache_kb, num_tokens = measure_kv_cache_size(caches)
    output_norm = output.norm().item()

    # Compute cosine similarity to baseline
    if baseline_output is not None:
        cos_sim = F.cosine_similarity(
            output.flatten().unsqueeze(0),
            baseline_output.flatten().unsqueeze(0),
        ).item()
    else:
        cos_sim = 1.0  # baseline compared to itself

    return ExperimentResult(
        name=name,
        cache_memory_kb=cache_kb,
        output_norm=output_norm,
        output_cosine_sim=cos_sim,
        forward_time_ms=elapsed_ms,
        cache_ratio=1.0,  # will be set relative to MHA
        num_cached_tokens=num_tokens,
    )


def create_model_and_run(
    name: str,
    attention_factory,
    x: torch.Tensor,
    hidden_dim: int,
    num_layers: int,
    seed_state: torch.Tensor,
    baseline_output: Optional[torch.Tensor] = None,
) -> Tuple[ExperimentResult, torch.Tensor]:
    """
    Create a transformer with the given attention variant and run it.

    WHY reset random state: We want the FFN and LayerNorm weights to be
    identical across variants.  Only the attention mechanism differs.
    This isolates the attention variant's impact from random initialization.
    """
    torch.manual_seed(42)  # Same initialization for non-attention weights
    model = MiniTransformer(hidden_dim, num_layers, attention_factory)
    model.eval()

    with torch.no_grad():
        output, caches = model(x)

    result = run_experiment(name, model, x, baseline_output)

    return result, output


# =============================================================================
# Main Experiment Suite
# =============================================================================

def run_all_experiments() -> List[ExperimentResult]:
    """
    Run all attention variants and compare them.

    The experimental protocol:
    1. Create random input (simulating embedded tokens)
    2. Run MHA as baseline
    3. Run each variant with identical non-attention weights
    4. Compare KV cache size and output quality
    """
    print()
    print("=" * 90)
    print("  RUNNING ATTENTION VARIANT EXPERIMENTS")
    print(f"  Hidden dim: {BASE_HIDDEN_DIM} | Head dim: {BASE_HEAD_DIM} | "
          f"Layers: {BASE_NUM_LAYERS} | Seq len: {BASE_SEQ_LEN} | Batch: {BATCH_SIZE}")
    print("=" * 90)
    print()

    # Create input data
    x = torch.randn(BATCH_SIZE, BASE_SEQ_LEN, BASE_HIDDEN_DIM)
    seed_state = torch.get_rng_state()

    results: List[ExperimentResult] = []

    # --- 1. MHA Baseline ---
    print("  [1/5] Multi-Head Attention (MHA) — BASELINE")
    print("        4 query heads, 4 KV heads — full KV cache, best quality")

    def mha_factory():
        return MultiHeadAttention(BASE_HIDDEN_DIM, num_heads=4, head_dim=BASE_HEAD_DIM)

    mha_result, mha_output = create_model_and_run(
        "MHA (baseline)", mha_factory, x,
        BASE_HIDDEN_DIM, BASE_NUM_LAYERS, seed_state
    )
    results.append(mha_result)
    print(f"        Cache: {mha_result.cache_memory_kb:.1f} KB | "
          f"Tokens cached: {mha_result.num_cached_tokens} | "
          f"Time: {mha_result.forward_time_ms:.1f} ms")
    print()

    # --- 2. GQA ---
    print("  [2/5] Grouped-Query Attention (GQA-2) — THE PRACTICAL CHOICE")
    print("        4 query heads, 2 KV heads — 2x cache reduction")

    def gqa_factory():
        return GroupedQueryAttention(
            BASE_HIDDEN_DIM, num_q_heads=4, num_kv_heads=2, head_dim=BASE_HEAD_DIM
        )

    gqa_result, gqa_output = create_model_and_run(
        "GQA-2", gqa_factory, x,
        BASE_HIDDEN_DIM, BASE_NUM_LAYERS, seed_state, mha_output
    )
    results.append(gqa_result)
    print(f"        Cache: {gqa_result.cache_memory_kb:.1f} KB | "
          f"Tokens cached: {gqa_result.num_cached_tokens} | "
          f"Time: {gqa_result.forward_time_ms:.1f} ms")
    print(f"        Quality vs MHA: cosine_sim = {gqa_result.output_cosine_sim:.4f}")
    print()

    # --- 3. MQA ---
    print("  [3/5] Multi-Query Attention (MQA) — MAXIMUM COMPRESSION")
    print("        4 query heads, 1 KV head — 4x cache reduction")

    def mqa_factory():
        return MultiQueryAttention(BASE_HIDDEN_DIM, num_q_heads=4, head_dim=BASE_HEAD_DIM)

    mqa_result, mqa_output = create_model_and_run(
        "MQA", mqa_factory, x,
        BASE_HIDDEN_DIM, BASE_NUM_LAYERS, seed_state, mha_output
    )
    results.append(mqa_result)
    print(f"        Cache: {mqa_result.cache_memory_kb:.1f} KB | "
          f"Tokens cached: {mqa_result.num_cached_tokens} | "
          f"Time: {mqa_result.forward_time_ms:.1f} ms")
    print(f"        Quality vs MHA: cosine_sim = {mqa_result.output_cosine_sim:.4f}")
    print()

    # --- 4. Sliding Window ---
    window_size = 128  # Only attend to last 128 tokens
    print(f"  [4/5] Sliding Window Attention (window={window_size}) — CONSTANT MEMORY")
    print(f"        Cache capped at {window_size} tokens regardless of context length")

    def window_factory():
        return SlidingWindowAttention(
            BASE_HIDDEN_DIM, num_heads=4, head_dim=BASE_HEAD_DIM,
            window_size=window_size
        )

    window_result, window_output = create_model_and_run(
        f"Sliding-{window_size}", window_factory, x,
        BASE_HIDDEN_DIM, BASE_NUM_LAYERS, seed_state, mha_output
    )
    results.append(window_result)
    print(f"        Cache: {window_result.cache_memory_kb:.1f} KB | "
          f"Tokens cached: {window_result.num_cached_tokens} | "
          f"Time: {window_result.forward_time_ms:.1f} ms")
    print(f"        Quality vs MHA: cosine_sim = {window_result.output_cosine_sim:.4f}")
    print()

    # --- 5. Token Eviction ---
    eviction_budget = 192  # Keep at most 192 tokens
    print(f"  [5/5] Token Eviction (budget={eviction_budget}) — SMART APPROXIMATION")
    print(f"        Keep first 16 + last 64 + top-{eviction_budget - 80} by attention score")

    def eviction_factory():
        return EvictionAttention(
            BASE_HIDDEN_DIM, num_heads=4, head_dim=BASE_HEAD_DIM,
            budget=eviction_budget, keep_first=16, keep_last=64
        )

    eviction_result, eviction_output = create_model_and_run(
        f"Eviction-{eviction_budget}", eviction_factory, x,
        BASE_HIDDEN_DIM, BASE_NUM_LAYERS, seed_state, mha_output
    )
    results.append(eviction_result)
    print(f"        Cache: {eviction_result.cache_memory_kb:.1f} KB | "
          f"Tokens cached: {eviction_result.num_cached_tokens} | "
          f"Time: {eviction_result.forward_time_ms:.1f} ms")
    print(f"        Quality vs MHA: cosine_sim = {eviction_result.output_cosine_sim:.4f}")
    print()

    # Set cache ratios relative to MHA baseline
    mha_cache = mha_result.cache_memory_kb
    for r in results:
        r.cache_ratio = r.cache_memory_kb / mha_cache if mha_cache > 0 else 0

    return results


def print_comparison_table(results: List[ExperimentResult]) -> None:
    """Print a formatted comparison table of all variants."""
    print()
    print("=" * 90)
    print("  COMPARISON TABLE — Quality vs Memory Tradeoff")
    print("=" * 90)
    print()
    print(f"  {'Variant':<22} {'Cache (KB)':>11} {'Ratio':>8} "
          f"{'Tokens':>8} {'Cos Sim':>9} {'Time (ms)':>10}")
    print(f"  {'-'*22} {'-'*11} {'-'*8} {'-'*8} {'-'*9} {'-'*10}")

    for r in results:
        sim_str = f"{r.output_cosine_sim:.4f}" if r.output_cosine_sim < 1.0 else "1.0000"
        print(f"  {r.name:<22} {r.cache_memory_kb:>10.1f}  {r.cache_ratio:>7.2f}x "
              f"{r.num_cached_tokens:>7}  {sim_str:>8}  {r.forward_time_ms:>9.1f}")

    print()


def print_scaling_projection(results: List[ExperimentResult]) -> None:
    """
    Project KV cache savings to real model scales.

    WHY this projection matters: Our experiment uses a tiny model.
    The RATIOS carry over perfectly to real models because KV cache
    compression is a multiplicative factor on the cache size formula.
    """
    print()
    print("=" * 90)
    print("  PROJECTION TO REAL MODELS — What These Ratios Mean at Scale")
    print("=" * 90)
    print()
    print("  Applying measured compression ratios to Llama-3-8B at 8K context (FP16 cache):")
    print()

    # Llama-3-8B baseline: 32 layers, 8 KV heads (GQA-8), 128 head_dim
    # KV cache at 8K: 2 * 32 * 8 * 128 * 8192 * 2 = 1,073,741,824 bytes = 1024 MB
    baseline_mb = 2 * 32 * 8 * 128 * 8192 * 2 / (1024 ** 2)

    print(f"  Llama-3-8B MHA equivalent KV cache at 8K: {baseline_mb:.0f} MB")
    print(f"  (Actual Llama-3-8B uses GQA-8, so real cache is 4x smaller = {baseline_mb/4:.0f} MB)")
    print()

    for r in results:
        projected_mb = baseline_mb * r.cache_ratio
        fits_4gb = projected_mb < 3500  # ~3.5 GB available after weights

        # WHY 3500 MB: Llama-3-8B in INT8 is ~8 GB weights... it doesn't fit.
        # Let's use Llama-3.2-3B instead for a realistic projection.
        # 3B INT8 = ~3 GB weights, leaves ~1 GB for cache on a 4 GB budget.
        projected_3b = 2 * 28 * 8 * 128 * 8192 * 2 / (1024 ** 2) * r.cache_ratio
        fits_3b = projected_3b < 1000  # ~1 GB available after 3B weights

        status_3b = "FITS" if fits_3b else "OVERFLOW"

        print(f"  {r.name:<22}: "
              f"8B@8K = {projected_mb:>7.0f} MB | "
              f"3B@8K = {projected_3b:>7.0f} MB [{status_3b}]")

    print()
    print("  KEY INSIGHT: GQA is already built into Llama-3, so the baseline IS GQA-8.")
    print("  Adding sliding window or token eviction ON TOP of GQA gives further savings.")
    print("  The compounding effect (GQA + sliding window) is what makes edge deployment viable.")
    print()


def print_technique_guide() -> None:
    """Print practical guidance on when to use each technique."""
    print()
    print("=" * 90)
    print("  PRACTICAL GUIDE — Which Technique When?")
    print("=" * 90)
    print()
    print("  These aren't academic exercises — production edge models MUST use")
    print("  at least one of these techniques.  Here's the decision framework:")
    print()
    print("  +-------------------+------------------+------------------+------------------+")
    print("  | Technique         | Memory Savings   | Quality Impact   | Use When         |")
    print("  +-------------------+------------------+------------------+------------------+")
    print("  | GQA               | 2-4x             | Minimal          | Always (default) |")
    print("  | MQA               | Nx (N=q_heads)   | Small            | Extreme memory   |")
    print("  | Sliding Window    | Unbounded->Fixed  | Loses long-range | Chat, code       |")
    print("  | Token Eviction    | 2-4x             | Task-dependent   | RAG, agentic     |")
    print("  | KV Quantization   | 2x (FP16->INT8)  | Small if careful | Always with GQA  |")
    print("  +-------------------+------------------+------------------+------------------+")
    print()
    print("  RECOMMENDED STACK FOR EDGE:")
    print("    1. Start with a GQA model (Llama 3.2, Phi-3)")
    print("    2. Add KV cache quantization (FP16 -> INT8)")
    print("    3. If still too large, add sliding window for non-critical layers")
    print("    4. For agentic workloads, consider token eviction to preserve")
    print("       system prompt + tool definitions while evicting old conversation")
    print()
    print("  WHAT QUALCOMM QNN SUPPORTS:")
    print("    - GQA: Native support in graph compilation")
    print("    - KV quantization: Configurable per-tensor quantization")
    print("    - Sliding window: Can be implemented as a custom op")
    print("    - Token eviction: Requires host-side cache management")
    print()


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print()
    print("=" * 90)
    print("  KV CACHE COMPRESSION — PRACTICAL TECHNIQUES FOR EDGE DEPLOYMENT")
    print("  Building and comparing real attention mechanism variants")
    print("=" * 90)
    print()
    print("  MOTIVATION:")
    print("  The KV cache grows linearly with context length.  On a mobile device")
    print("  with 4 GB available for AI, a 3B model overflows at ~4K-8K context.")
    print("  These compression techniques push that wall back — sometimes dramatically.")
    print()

    # Run all experiments
    results = run_all_experiments()

    # Print comparison
    print_comparison_table(results)

    # Project to real model scales
    print_scaling_projection(results)

    # Practical guidance
    print_technique_guide()

    print()
    print("  CONCLUSION:")
    print("  KV cache compression is not optional for edge deployment — it's mandatory.")
    print("  The question is not WHETHER to compress, but WHICH techniques to combine.")
    print("  GQA + KV quantization is the minimum viable stack.  Add sliding window or")
    print("  token eviction for long-context workloads.")
    print()
    print("  See README.md for the full architectural context and Patterson paper references.")
    print()
