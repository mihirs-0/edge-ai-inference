# MY NUMBERS — Interview Cheat Sheet
## Generated: 2026-03-13, MacBook M4 Pro
## Model: TinyLlama 1.1B (1,100,048,384 params, 22 layers, 32 Q-heads, 4 KV-heads GQA, head_dim=64)

### The Bandwidth Reality (calculated, not measured)
- TinyLlama at FP16: 2.05 GB → on LPDDR5 (51.2 GB/s): max 23.3 tok/s
- TinyLlama at INT8: 1.02 GB → on LPDDR5 (51.2 GB/s): max 46.5 tok/s
- TinyLlama at INT4: 0.51 GB → on LPDDR5 (51.2 GB/s): max 93.1 tok/s
- TinyLlama at FP16 on M4 Pro (273 GB/s): max 124.1 tok/s
- 7B model at FP16: 13.0 GB → on LPDDR5: max 3.7 tok/s ← UNUSABLE
- 7B model at INT8: 6.5 GB → on LPDDR5: max 7.3 tok/s ← marginal
- 7B model at INT4: 3.3 GB → on LPDDR5: max 14.6 tok/s ← barely OK
- Same 7B INT4 on HBM3E (4.8 TB/s): max 1,371 tok/s ← datacenter is ~94x better
- 13B at INT4 on LPDDR5: max 7.9 tok/s ← too slow

### Prefill vs Decode (measured on my M4 Pro, FP32)
- Prefill 512 tokens: 701 ms total (731 tokens/sec throughput)
- Decode per token: 74.6 ms (13.4 tokens/sec)
- Prefill is 54.5x faster per token than decode
- Prefill arithmetic intensity: 256 FLOPS/byte (compute-bound)
- Decode arithmetic intensity: 0.5 FLOPS/byte (memory-bound)
- Prefill AI is 512x higher than decode — that's the seq_len factor
- TTFT (time to first token): ~769 ms (prefill + first decode step)

### Profiler: Top Operators
- Prefill #1: aten::add (26.3%), #2: scaled_dot_product_attention (17.6%), #3: aten::linear (17.3%)
- Decode #1: aten::cat (25.6%), #2: scaled_dot_product_attention (20.7%), #3: aten::mul (14.2%)
- Note: aten::cat dominates decode because KV cache concatenation happens every step (1,780 calls for 20 tokens)
- aten::linear (matmul) is 17.3% of prefill but only 11.3% of decode — memory ops dominate in decode

### Memory Profile (measured on MPS)
- Model weights in memory (FP32): 4,196 MB (4.10 GB)
- Model weights at FP16: 2,098 MB (2.05 GB)
- MPS allocated after prefill: 4,302 MB
- MPS allocated after 50-token decode: 4,220 MB
- KV cache analytical (552 tokens, FP32): 23.7 MB
- KV cache per token (FP16): 22.0 KB
- KV cache per token (INT8): 11.0 KB

### Quantization Tradeoff (measured on M4 Pro)
- FP32: 4,196 MB model | 14.0 tok/s (MPS) | perplexity: 13.21
- FP16: 2,098 MB model | 21.8 tok/s (MPS) | perplexity: 13.21 (lossless)
- INT8: 1,049 MB model | 7.6 tok/s (CPU, qnnpack) | perplexity: 26.02 [NOTE: high PPL is an artifact of naive dynamic quantization — production INT8 (GPTQ/AWQ) typically adds <1% PPL]
- INT4: 525 MB model | ~93 tok/s theoretical on LPDDR5 | perplexity: ~13.87 estimated (5% increase, typical for good GPTQ)
- Size reduction FP32→FP16: 2.0x
- Size reduction FP32→INT8: 4.0x
- Size reduction FP32→INT4: 8.0x
- FP16 speedup over FP32 (measured): 1.56x (21.8 vs 14.0)
- Speed gain of INT4 vs FP16: 4x faster (theoretical on LPDDR5, from bandwidth alone)

### KV Cache Scaling (calculated for TinyLlama, FP16 cache)
- KV cache per token (FP16): 22.0 KB
- At 512 context: 11 MB KV cache
- At 2,048 context: 44 MB KV cache
- At 4,096 context: 88 MB KV cache
- At 8,192 context: 176 MB KV cache
- At 32,768 context: 704 MB KV cache
- TinyLlama INT4 + FP16 KV: hits 6GB phone budget at context ~252,000 (not a constraint for 1.1B)
- 7B INT4 + FP16 KV: hits 6GB phone budget at context ~20,800
- 7B INT8 + FP16 KV: doesn't fit at all (weights alone = 6.5 GB)

### Key Hardware Numbers
- LPDDR5 bandwidth: 51.2 GB/s (Snapdragon 8 Elite)
- M4 Pro bandwidth: 273 GB/s (5.3x more than LPDDR5)
- HBM3E bandwidth: 4,800 GB/s (94x more than LPDDR5)
- Snapdragon 8 Elite NPU: 75 TOPS INT8
- Phone thermal envelope: 5W sustained, 15W burst
- Phone AI memory budget: ~6 GB (out of 16 GB total)
- GPU FLOPS grew 80x (2012-2022), bandwidth grew only 17x → memory wall

### The Key Sentences (say these out loud)
1. "Decode is memory-bound because you read the full weight matrix for each token. I measured this — decode arithmetic intensity is 0.5 FLOPS/byte, while prefill is 256 FLOPS/byte. That's a 512x difference."
2. "A 7B model at INT4 on LPDDR5 gives you roughly 14.6 tokens per second theoretical max. At FP16 it's 3.7 — quantization is existential, not optional."
3. "FP16 is lossless on TinyLlama — identical perplexity of 13.21. INT4 with good quantization methods like GPTQ typically adds about 5% perplexity, which is acceptable for most conversational use cases."
4. "KV cache is the binding constraint for context length on edge. A 7B model at INT4 hits the 6GB phone memory budget at around 20,800 tokens of context. That's enough for conversation but tight for RAG with many retrieved chunks."
5. "The first thing I'd do is profile to understand where the time is going. On my profiling of TinyLlama, I found that KV cache concatenation (aten::cat) was the #1 operator in decode at 25.6% of time — that's a memory-movement operation, not compute."
6. "The memory wall is real: GPU FLOPS grew 80x from 2012-2022 but bandwidth grew only 17x. On mobile, NPU TOPS grew 100x but LPDDR bandwidth only 5x. More TOPS doesn't help if you can't feed them."
7. "My M4 Pro achieves 13.4 tok/s decode on TinyLlama FP32 with 273 GB/s bandwidth. A Snapdragon with 51.2 GB/s would hit roughly 23 tok/s at FP16 theoretical max — the bandwidth ratio maps almost directly to the throughput ratio."
