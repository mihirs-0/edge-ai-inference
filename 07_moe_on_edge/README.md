# 07: Mixture-of-Experts on Edge Devices

> Patterson et al.: *"MoE allows model size to grow significantly... While helping training, MoE exacerbates inference by expanding memory."*

## The Core Problem

Mixture-of-Experts (MoE) was designed for **training efficiency**: more parameters yield better quality, and sparse activation keeps compute cost low. An 8-expert MoE with top-2 routing gives you 8x the parameters at roughly 2x the per-token compute of a single expert.

But edge inference is **memory-bandwidth-limited**, not compute-limited. MoE's advantage flips into a liability:

| Dimension | Dense 7B | Mixtral 8x7B (MoE) |
|-----------|----------|---------------------|
| Total params | 7B | 46.7B |
| Active params/token | 7B | ~12.9B |
| Memory (INT4) | 3.5 GB | 23.4 GB |
| FLOPs/token | ~14 GFLOP | ~25.8 GFLOP |

The MoE uses only ~28% of its parameters per token, but needs **100% of them in memory**. On a phone with 6 GB usable DRAM, the dense model fits; the MoE doesn't even come close.

## The Memory vs Compute Tradeoff on Edge

```
                     Cloud/Datacenter          Edge Device
                     ─────────────────         ───────────
Compute budget:      Abundant (GPU/TPU)        Limited (NPU)
Memory budget:       Large (80+ GB HBM)        Tiny (4-12 GB LPDDR)
Bottleneck:          Compute (usually)         Memory (almost always)
MoE benefit:         More params, same FLOPs   More params, same FLOPs
MoE cost:            Negligible (memory OK)    Prohibitive (memory NOT OK)
```

In the cloud, MoE is nearly free: you have the memory to store all experts, and you save on compute. On edge, MoE's extra memory demand is the dealbreaker.

## Expert Offloading: The Key Technique

When the full MoE doesn't fit in DRAM, **expert offloading** stores experts on flash/UFS storage and loads them on-demand:

```
┌──────────────────────────────┐
│          DRAM (6 GB)         │
│  ┌─────────────────────────┐ │
│  │  Shared layers (always) │ │    ← Attention, embeddings, LayerNorm
│  │  Router (always)        │ │    ← Tiny: hidden_dim × num_experts
│  │  Active experts (top-k) │ │    ← Loaded on-demand per token
│  └─────────────────────────┘ │
└──────────────────────────────┘
              ↑ load on demand
┌──────────────────────────────┐
│     Flash / UFS (128 GB)     │
│  ┌────┐ ┌────┐ ┌────┐       │
│  │ E0 │ │ E1 │ │... │ │ E7 │ │    ← All experts stored here
│  └────┘ └────┘ └────┘       │
└──────────────────────────────┘
```

**Why this works:**
- Experts are **read-only** during inference (no gradient updates)
- Experts are accessed **sparsely** (only top-k of N per token)
- Flash is **large and cheap** (128-512 GB on modern phones)

**Why this hurts:**
- Flash bandwidth (~1.8 GB/s UFS 4.0) is **28x slower** than DRAM (~51 GB/s LPDDR5X)
- Loading a 500 MB expert from flash takes ~278 ms -- an eternity for interactive apps
- Expert caching and prefetching are essential mitigations

This connects directly to the flash-tiered storage architecture from `05_edge_specific/`: the same principle of keeping hot data in DRAM and cold data on flash applies to expert management.

## When MoE Wins and Loses on Edge

### MoE Loses (most phone deployments)

- **Memory < 8 GB usable**: Can't fit meaningful MoE even at INT4
- **Latency budget < 50 ms/token**: No room for offloading jitter
- **No fast flash (eMMC)**: Offloading latency is unusable
- **NPU-accelerated inference**: MoE's conditional paths may not map to NPU

### MoE Wins (specific edge scenarios)

- **12+ GB devices** (edge servers, IoT hubs): Enough memory to fit small MoEs
- **Batch processing**: Expert caching amortizes I/O over many tokens
- **Relaxed latency** (> 500 ms/token): Offloading overhead is tolerable
- **Future hardware**: UFS 5.0 (3.5 GB/s) and larger DRAM budgets improve the calculus

### Decision Rules (in priority order)

1. **Memory < 3 GB** → Dense only. No room for MoE.
2. **Latency < 50 ms/token** → Dense. Offloading adds unpredictable spikes.
3. **Memory > 8 GB AND latency > 200 ms** → Consider MoE. Enough headroom.
4. **Fast flash AND latency > 500 ms** → MoE with offloading is viable.
5. **Default** → Dense. Simpler, more predictable, better NPU support.

## Scripts in This Module

| Script | What It Does |
|--------|-------------|
| `01_expert_memory_calc.py` | Calculates total vs active memory for real MoE configs (Mixtral, hypothetical edge MoEs). Device feasibility matrix across precisions. Shows exactly where the memory wall hits. |
| `02_expert_offloading.py` | Builds a real PyTorch MoE and simulates expert offloading with flash latency. Measures routing/loading/compute breakdown. Tests LRU caching and bandwidth sweeps. |
| `03_moe_vs_dense_edge.py` | Head-to-head dense vs MoE comparison: quality proxy, throughput, memory. Decision matrix for deployment. Shows that dense wins on most phones. |

## Key Numbers to Remember

| Metric | Value | Source |
|--------|-------|--------|
| LPDDR5X bandwidth | ~51 GB/s | Snapdragon 8 Gen 3 |
| UFS 4.0 bandwidth | ~1.8 GB/s | Sequential read |
| DRAM/Flash gap | ~28x | 51.2 / 1.8 |
| Mixtral expert size (INT4) | ~2.5 GB | 46.7B / 8 experts / 2 bytes→0.5 |
| Expert load time (INT4, UFS 4.0) | ~1.4 sec | 2.5 GB / 1.8 GB/s |
| Usable DRAM (flagship phone) | ~6 GB | After OS + apps |
| Smallest viable edge MoE | ~2B total (INT4 = 1 GB) | 4x0.25B, top-1 |

## Connection to Other Modules

- **01_profiling/**: Profile the actual operator breakdown of MoE routing and expert FFNs
- **02_quantization/**: INT4 quantization is mandatory for edge MoE -- see precision impact in script 01
- **03_kv_cache/**: KV cache competes with experts for DRAM budget; both must fit simultaneously
- **05_edge_specific/**: Flash-tiered storage architecture applies directly to expert offloading
- **06_agentic_eval/**: Quality evaluation matters -- does MoE's extra capacity translate to measurably better output?

## The Bottom Line

**For phones: use dense models.** They're simpler, more predictable, better optimized on NPUs, and memory-efficient.

**For edge servers: consider MoE.** With 12+ GB DRAM and relaxed latency, MoE delivers more capacity per FLOP.

**For the future:** As flash bandwidth improves (UFS 5.0+) and DRAM budgets grow (16+ GB phones), MoE on mobile becomes increasingly viable. Expert offloading infrastructure built today will pay off as hardware catches up.
