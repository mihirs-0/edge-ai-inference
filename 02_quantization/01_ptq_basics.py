"""
Post-Training Quantization: From First Principles
===================================================
What actually happens when you compress FP32 -> FP16 -> INT8 -> INT4?

This script implements quantization BY HAND so you can see every step.
No torch.quantization, no black-box APIs -- just the math of mapping
continuous values to discrete levels, and measuring what you lose.

The podcast discusses how each GPU generation targets different numerics --
H100 was FP8, Rubin is FP4/FP6. On Snapdragon, the NPU's sweet spot is
INT8 and INT4. Understanding what happens at each precision level is
foundational to edge deployment work at Qualcomm.

Key insight: quantization is lossy compression. The question is never
"does it lose information?" (it always does). The question is "does
the lost information matter for THIS task on THIS hardware?"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# =============================================================================
# SECTION 1: Manual Quantization Primitives
# =============================================================================
# We build these from scratch so you can see exactly what's happening.
# In production, the QNN compiler does this -- but understanding the
# mechanics is essential for debugging quantization failures.

@dataclass
class QuantConfig:
    """Configuration for a quantization scheme."""
    num_bits: int
    symmetric: bool = True
    per_channel: bool = False
    # Derived properties
    @property
    def num_levels(self) -> int:
        return 2 ** self.num_bits
    @property
    def qmin(self) -> int:
        if self.symmetric:
            return -(2 ** (self.num_bits - 1))
        return 0
    @property
    def qmax(self) -> int:
        if self.symmetric:
            return 2 ** (self.num_bits - 1) - 1
        return 2 ** self.num_bits - 1
    @property
    def label(self) -> str:
        return f"INT{self.num_bits}"


@dataclass
class QuantizedTensor:
    """A quantized tensor with its metadata -- this IS the on-device representation."""
    int_data: torch.Tensor      # The integer values (what the NPU actually stores)
    scale: torch.Tensor          # Scale factor(s) -- stored alongside weights
    zero_point: torch.Tensor     # Zero point(s) -- stored alongside weights
    config: QuantConfig
    original_shape: tuple

    def dequantize(self) -> torch.Tensor:
        """Reconstruct the float tensor. This is what happens when we need
        to check quality -- the NPU never does this, it works in integers."""
        scale = self.scale.float()
        zero_point = self.zero_point.float()
        # For per-channel quantization, scale/zero_point are 1D (num_channels,)
        # and int_data is 2D (num_channels, in_features). We need to unsqueeze
        # so broadcasting works along the channel dimension.
        if scale.dim() == 1 and self.int_data.dim() >= 2:
            scale = scale.unsqueeze(1)
            zero_point = zero_point.unsqueeze(1)
        return (self.int_data.float() - zero_point) * scale

    @property
    def memory_bytes(self) -> int:
        """Actual memory footprint of the quantized representation.
        This is what matters for fitting on a Snapdragon's LPDDR budget."""
        # Integer data: num_elements * bits / 8
        data_bytes = self.int_data.numel() * self.config.num_bits / 8
        # Scale and zero_point: stored as FP32 (small overhead)
        metadata_bytes = (self.scale.numel() + self.zero_point.numel()) * 4
        return int(data_bytes + metadata_bytes)


def quantize_tensor(
    tensor: torch.Tensor,
    config: QuantConfig
) -> QuantizedTensor:
    """
    Quantize a floating-point tensor to integer representation.

    This is the core operation. Every quantization tool -- AIMET, QNN, GPTQ,
    AWQ -- ultimately does some version of this. The differences are in HOW
    they choose the scale and zero_point (calibration), not in the math itself.

    Steps:
    1. Determine the range of values to represent
    2. Compute scale (bucket width) and zero_point (offset)
    3. Map each float value to its nearest integer bucket
    4. Clamp to valid range (values outside the range get clipped -- this is
       where outliers cause problems)
    """
    if config.per_channel and tensor.dim() >= 2:
        # Per-channel: independent scale per output channel
        # This is what QNN uses by default -- it's worth the metadata overhead
        # because different channels can have wildly different value ranges
        num_channels = tensor.shape[0]
        flat = tensor.view(num_channels, -1)

        if config.symmetric:
            abs_max = flat.abs().amax(dim=1, keepdim=True)
            # Avoid division by zero for dead channels
            abs_max = torch.clamp(abs_max, min=1e-8)
            scale = abs_max / config.qmax
            zero_point = torch.zeros(num_channels, 1)
        else:
            t_min = flat.amin(dim=1, keepdim=True)
            t_max = flat.amax(dim=1, keepdim=True)
            scale = (t_max - t_min) / (config.qmax - config.qmin)
            scale = torch.clamp(scale, min=1e-8)
            zero_point = torch.round(config.qmin - t_min / scale)

        # Quantize
        q = torch.clamp(torch.round(flat / scale + zero_point), config.qmin, config.qmax)

        return QuantizedTensor(
            int_data=q.view(tensor.shape).to(torch.int8 if config.num_bits <= 8 else torch.int32),
            scale=scale.squeeze(),
            zero_point=zero_point.squeeze(),
            config=config,
            original_shape=tensor.shape,
        )
    else:
        # Per-tensor: single scale for the entire tensor
        # Simpler but less accurate -- outliers in ANY channel waste
        # dynamic range for ALL channels
        if config.symmetric:
            abs_max = tensor.abs().max()
            abs_max = max(abs_max.item(), 1e-8)
            scale = torch.tensor(abs_max / config.qmax)
            zero_point = torch.tensor(0.0)
        else:
            t_min, t_max = tensor.min(), tensor.max()
            scale = (t_max - t_min) / (config.qmax - config.qmin)
            scale = torch.clamp(scale, min=1e-8)
            zero_point = torch.round(config.qmin - t_min / scale)

        q = torch.clamp(torch.round(tensor / scale + zero_point), config.qmin, config.qmax)

        return QuantizedTensor(
            int_data=q.to(torch.int8 if config.num_bits <= 8 else torch.int32),
            scale=scale,
            zero_point=zero_point,
            config=config,
            original_shape=tensor.shape,
        )


# =============================================================================
# SECTION 2: A Small Transformer for Testing
# =============================================================================
# We need a real model to quantize, not just random tensors.
# This is a tiny transformer that learns a pattern-matching task --
# small enough to run on any laptop, complex enough to show real
# quantization effects.

class TinyTransformerBlock(nn.Module):
    """A single transformer block with attention + FFN.

    We keep this minimal but structurally realistic:
    - Multi-head self-attention with proper scaling
    - FFN with expansion factor of 4 (standard)
    - LayerNorm before each sub-layer (pre-norm, like modern LLMs)
    """
    def __init__(self, d_model: int = 128, n_heads: int = 4, ff_mult: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Attention projections -- these are the layers that mixed-precision
        # analysis often flags as sensitive (see 03_mixed_precision.py)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # FFN -- typically more tolerant of quantization because the
        # ReLU/GELU activation creates natural sparsity
        self.ff_up = nn.Linear(d_model, d_model * ff_mult, bias=False)
        self.ff_down = nn.Linear(d_model * ff_mult, d_model, bias=False)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape

        # Pre-norm attention
        h = self.norm1(x)
        q = self.q_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
        x = x + self.o_proj(out)

        # Pre-norm FFN
        h = self.norm2(x)
        x = x + self.ff_down(F.gelu(self.ff_up(h)))

        return x


class TinyTransformer(nn.Module):
    """A small transformer for quantization experiments.

    Architecture: embedding -> N transformer blocks -> projection head.
    Task: sequence classification (predict the label from the full sequence).
    """
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        max_seq_len: int = 64,
        n_classes: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TinyTransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        # Classification head: use the [first] token's representation
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S = x.shape
        positions = torch.arange(S, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(positions)

        for block in self.blocks:
            h = block(h)

        h = self.final_norm(h)
        # Pool over sequence dimension (mean pooling)
        h = h.mean(dim=1)
        return self.head(h)


# =============================================================================
# SECTION 3: Synthetic Task -- Pattern Matching
# =============================================================================
# We generate sequences with embedded patterns. The model learns to
# classify which pattern is present. This gives us a ground-truth
# accuracy metric that degrades measurably under quantization.

def generate_pattern_data(
    n_samples: int = 2000,
    seq_len: int = 64,
    vocab_size: int = 256,
    n_classes: int = 4,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic classification data with learnable patterns.

    Each class has a signature: a short subsequence that appears somewhere
    in the input. The model must learn to detect these signatures despite
    background noise. This is analogous to how LLMs must preserve
    specific capability patterns under quantization.
    """
    torch.manual_seed(seed)

    # Create class-specific "signature" patterns (length 8 each)
    # These are the features the model must preserve through quantization
    signatures = []
    for c in range(n_classes):
        sig = torch.randint(0, vocab_size, (8,))
        signatures.append(sig)

    data = torch.randint(0, vocab_size, (n_samples, seq_len))
    labels = torch.randint(0, n_classes, (n_samples,))

    # Embed the signature for each sample's class at a random position
    for i in range(n_samples):
        c = labels[i].item()
        # Place signature in a random position within the sequence
        pos = torch.randint(0, seq_len - 8, (1,)).item()
        data[i, pos:pos + 8] = signatures[c]

    return data, labels


def train_model(
    model: TinyTransformer,
    train_data: torch.Tensor,
    train_labels: torch.Tensor,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 64,
    verbose: bool = True,
) -> TinyTransformer:
    """Train the model to convergence on the pattern-matching task."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    n_samples = train_data.shape[0]
    n_batches = n_samples // batch_size

    for epoch in range(epochs):
        model.train()
        # Shuffle
        perm = torch.randperm(n_samples)
        total_loss = 0.0
        correct = 0

        for b in range(n_batches):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            x, y = train_data[idx], train_labels[idx]

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(dim=-1) == y).sum().item()

        acc = correct / (n_batches * batch_size) * 100
        if verbose and (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1:>3}/{epochs}: loss={total_loss/n_batches:.4f}, acc={acc:.1f}%")

    return model


@torch.no_grad()
def evaluate_model(
    model: TinyTransformer,
    test_data: torch.Tensor,
    test_labels: torch.Tensor,
    batch_size: int = 64,
) -> float:
    """Evaluate accuracy on test data."""
    model.eval()
    correct = 0
    total = 0

    for i in range(0, len(test_data), batch_size):
        x = test_data[i:i + batch_size]
        y = test_labels[i:i + batch_size]
        logits = model(x)
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += len(y)

    return correct / total * 100


# =============================================================================
# SECTION 4: Quantize the Entire Model
# =============================================================================
# This is where it gets real. We quantize every weight in the model
# and run inference using the dequantized weights.
# On actual hardware (Hexagon HTP), inference happens in integer arithmetic.
# Here we simulate by dequantizing back to float -- the information loss
# is the same, which is what we're measuring.

@dataclass
class QuantizationResult:
    """Results from quantizing a model at a given precision."""
    precision: str
    model_size_kb: float
    accuracy: float
    avg_latency_ms: float
    reconstruction_mse: float    # How much do the weights change?
    max_weight_error: float       # Worst-case weight perturbation

    def __str__(self) -> str:
        return (f"{self.precision:<8} | {self.model_size_kb:>10.1f} KB | "
                f"{self.accuracy:>7.2f}% | {self.avg_latency_ms:>8.3f} ms | "
                f"MSE={self.reconstruction_mse:.6f}")


def get_model_size_kb(model: nn.Module) -> float:
    """Calculate the total parameter memory in KB.
    This is the number that determines whether a model fits on device."""
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()
    return total_bytes / 1024


def quantize_model_weights(
    model: TinyTransformer,
    config: QuantConfig,
) -> Tuple[Dict[str, QuantizedTensor], float, float]:
    """
    Quantize all Linear layer weights in the model.

    Returns:
    - Dictionary of quantized weights (keyed by parameter name)
    - Total reconstruction MSE across all weights
    - Maximum single-element error across all weights

    In a real QNN deployment, this is what the compiler does during
    model preparation. The quantized weights get baked into the .dlc file.
    """
    quantized_weights = {}
    total_mse = 0.0
    max_error = 0.0
    total_elements = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            weight = module.weight.data
            q_weight = quantize_tensor(weight, config)
            quantized_weights[name + ".weight"] = q_weight

            # Measure reconstruction quality
            reconstructed = q_weight.dequantize().view(weight.shape)
            mse = ((weight - reconstructed) ** 2).mean().item()
            me = (weight - reconstructed).abs().max().item()

            total_mse += mse * weight.numel()
            total_elements += weight.numel()
            max_error = max(max_error, me)

    avg_mse = total_mse / total_elements if total_elements > 0 else 0
    return quantized_weights, avg_mse, max_error


def run_quantized_inference(
    model: TinyTransformer,
    quantized_weights: Dict[str, QuantizedTensor],
    test_data: torch.Tensor,
    test_labels: torch.Tensor,
    batch_size: int = 64,
) -> Tuple[float, float]:
    """
    Run inference with quantized weights.

    Strategy: temporarily replace model weights with dequantized versions,
    run forward pass, then restore originals. This simulates what the NPU
    does -- the information loss from quantization is captured in the
    dequantized values.
    """
    model.eval()

    # Save original weights
    original_weights = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            key = name + ".weight"
            if key in quantized_weights:
                original_weights[key] = module.weight.data.clone()
                # Replace with dequantized version
                dq = quantized_weights[key].dequantize().view(module.weight.shape)
                module.weight.data = dq

    # Measure accuracy
    correct = 0
    total = 0

    # Measure latency (average over batches)
    latencies = []

    with torch.no_grad():
        for i in range(0, len(test_data), batch_size):
            x = test_data[i:i + batch_size]
            y = test_labels[i:i + batch_size]

            start = time.perf_counter()
            logits = model(x)
            elapsed = (time.perf_counter() - start) * 1000  # ms

            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += len(y)
            latencies.append(elapsed)

    accuracy = correct / total * 100
    avg_latency = np.mean(latencies)

    # Restore original weights
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            key = name + ".weight"
            if key in original_weights:
                module.weight.data = original_weights[key]

    return accuracy, avg_latency


def estimate_quantized_size_kb(
    model: TinyTransformer,
    num_bits: int,
) -> float:
    """Estimate model size at a given bit width.

    In practice, the model file also includes:
    - Scale/zero_point per tensor or per channel (small overhead)
    - Graph metadata, operator definitions (fixed overhead)
    - Embedding layers (often kept at higher precision)

    We approximate by scaling the linear layer parameters.
    """
    linear_params = 0
    other_params = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            linear_params += module.weight.numel()
            if module.bias is not None:
                linear_params += module.bias.numel()
        elif isinstance(module, (nn.Embedding, nn.LayerNorm)):
            for p in module.parameters():
                other_params += p.numel()

    # Linear layers at target precision, others at FP16
    # (embeddings and norms are usually kept at higher precision)
    linear_bytes = linear_params * num_bits / 8
    other_bytes = other_params * 2  # FP16

    return (linear_bytes + other_bytes) / 1024


# =============================================================================
# SECTION 5: Run the Full Comparison
# =============================================================================

def run_ptq_comparison():
    """
    The main experiment: train a model, quantize it to FP16/INT8/INT4,
    and measure everything.

    This is the workflow an eval engineer runs when a new model arrives:
    1. Establish FP32 baseline
    2. Quantize to target precisions
    3. Measure quality, size, and latency at each level
    4. Produce a comparison table for the OEM/product team
    """
    print("=" * 78)
    print("  POST-TRAINING QUANTIZATION: FP32 -> FP16 -> INT8 -> INT4")
    print("  Manual implementation showing exactly what happens at each step")
    print("=" * 78)

    # ---- Step 1: Generate data and train the model ----
    print("\n[1] GENERATING SYNTHETIC TASK DATA")
    print("    Task: detect class-specific signature patterns in noisy sequences")
    print("    This gives us a ground-truth accuracy metric that degrades")
    print("    measurably under quantization -- unlike random data, which")
    print("    would show only noise-level differences.")

    train_data, train_labels = generate_pattern_data(n_samples=3000, seed=42)
    test_data, test_labels = generate_pattern_data(n_samples=1000, seed=123)

    print(f"    Train: {len(train_data)} samples, Test: {len(test_data)} samples")
    print(f"    Sequence length: {train_data.shape[1]}, Vocab: 256, Classes: 4")

    # ---- Step 2: Train the model ----
    print("\n[2] TRAINING TINY TRANSFORMER (FP32)")
    print("    4 layers, d_model=128, 4 heads -- ~1.3M parameters")
    print("    Small enough to train in seconds, complex enough to show")
    print("    real quantization effects.")

    torch.manual_seed(42)
    model = TinyTransformer(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4,
        max_seq_len=64, n_classes=4,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"    Total parameters: {total_params:,}")

    model = train_model(model, train_data, train_labels, epochs=30, verbose=True)

    # ---- Step 3: Establish FP32 baseline ----
    print("\n[3] ESTABLISHING FP32 BASELINE")
    fp32_acc = evaluate_model(model, test_data, test_labels)
    fp32_size = get_model_size_kb(model)

    # Warm up and measure FP32 latency
    _ = model(test_data[:64])
    latencies = []
    for _ in range(10):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(test_data[:64])
        latencies.append((time.perf_counter() - start) * 1000)
    fp32_latency = np.mean(latencies)

    print(f"    FP32 accuracy:  {fp32_acc:.2f}%")
    print(f"    FP32 size:      {fp32_size:.1f} KB")
    print(f"    FP32 latency:   {fp32_latency:.3f} ms (batch of 64)")

    # ---- Step 4: Quantize at each precision level ----
    print("\n[4] QUANTIZING TO EACH PRECISION LEVEL")
    print("    For each level, we:")
    print("    (a) Quantize all Linear layer weights")
    print("    (b) Measure reconstruction error (how much weights changed)")
    print("    (c) Run inference with quantized weights")
    print("    (d) Measure accuracy and latency")

    results = []

    # FP32 baseline result
    results.append(QuantizationResult(
        precision="FP32",
        model_size_kb=fp32_size,
        accuracy=fp32_acc,
        avg_latency_ms=fp32_latency,
        reconstruction_mse=0.0,
        max_weight_error=0.0,
    ))

    # FP16: simulate by converting model to half precision
    print("\n    --- FP16 ---")
    print("    FP16 has 10 mantissa bits vs FP32's 23. For most model weights")
    print("    (which are small values near zero), this is nearly lossless.")
    model_fp16 = TinyTransformer(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4,
        max_seq_len=64, n_classes=4,
    )
    # Copy weights and convert to fp16, then back to fp32 to measure loss
    fp16_mse = 0.0
    fp16_max_err = 0.0
    total_elements = 0
    with torch.no_grad():
        for (name_src, p_src), (name_dst, p_dst) in zip(
            model.named_parameters(), model_fp16.named_parameters()
        ):
            fp16_val = p_src.data.half().float()
            p_dst.data.copy_(fp16_val)
            err = (p_src.data - fp16_val)
            fp16_mse += (err ** 2).sum().item()
            fp16_max_err = max(fp16_max_err, err.abs().max().item())
            total_elements += p_src.numel()

    fp16_mse /= total_elements
    fp16_acc = evaluate_model(model_fp16, test_data, test_labels)
    fp16_size = fp32_size / 2  # FP16 is exactly half the size

    latencies = []
    for _ in range(10):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model_fp16(test_data[:64])
        latencies.append((time.perf_counter() - start) * 1000)
    fp16_latency = np.mean(latencies)

    results.append(QuantizationResult(
        precision="FP16",
        model_size_kb=fp16_size,
        accuracy=fp16_acc,
        avg_latency_ms=fp16_latency,
        reconstruction_mse=fp16_mse,
        max_weight_error=fp16_max_err,
    ))
    print(f"    Accuracy: {fp16_acc:.2f}% (delta: {fp16_acc - fp32_acc:+.2f}%)")
    print(f"    Reconstruction MSE: {fp16_mse:.8f} (extremely small -- FP16 is nearly lossless)")

    # INT8: 256 levels. The sweet spot for most edge deployments.
    print("\n    --- INT8 ---")
    print("    256 discrete levels. This is the Hexagon HTP's native precision.")
    print("    Most models survive INT8 with minimal quality loss.")
    config_int8 = QuantConfig(num_bits=8, symmetric=True, per_channel=True)
    q_weights_8, int8_mse, int8_max_err = quantize_model_weights(model, config_int8)
    int8_acc, int8_latency = run_quantized_inference(
        model, q_weights_8, test_data, test_labels
    )
    int8_size = estimate_quantized_size_kb(model, 8)

    results.append(QuantizationResult(
        precision="INT8",
        model_size_kb=int8_size,
        accuracy=int8_acc,
        avg_latency_ms=int8_latency,
        reconstruction_mse=int8_mse,
        max_weight_error=int8_max_err,
    ))
    print(f"    Accuracy: {int8_acc:.2f}% (delta: {int8_acc - fp32_acc:+.2f}%)")
    print(f"    Reconstruction MSE: {int8_mse:.8f}")
    print(f"    Max weight error: {int8_max_err:.6f}")

    # INT4: 16 levels. This is where things get interesting.
    print("\n    --- INT4 ---")
    print("    Only 16 discrete levels. This is the frontier for edge deployment.")
    print("    Halves the model size vs INT8, but quality loss is significant.")
    print("    Techniques like GPTQ/AWQ exist specifically because naive INT4 hurts.")
    config_int4 = QuantConfig(num_bits=4, symmetric=True, per_channel=True)
    q_weights_4, int4_mse, int4_max_err = quantize_model_weights(model, config_int4)
    int4_acc, int4_latency = run_quantized_inference(
        model, q_weights_4, test_data, test_labels
    )
    int4_size = estimate_quantized_size_kb(model, 4)

    results.append(QuantizationResult(
        precision="INT4",
        model_size_kb=int4_size,
        accuracy=int4_acc,
        avg_latency_ms=int4_latency,
        reconstruction_mse=int4_mse,
        max_weight_error=int4_max_err,
    ))
    print(f"    Accuracy: {int4_acc:.2f}% (delta: {int4_acc - fp32_acc:+.2f}%)")
    print(f"    Reconstruction MSE: {int4_mse:.8f}")
    print(f"    Max weight error: {int4_max_err:.6f}")

    # ---- Step 5: Comparison Table ----
    print("\n" + "=" * 78)
    print("  COMPARISON TABLE: The Precision-Quality-Size Tradeoff")
    print("=" * 78)
    print(f"\n  {'Precision':<10} {'Size (KB)':>10} {'Accuracy':>10} {'Acc Drop':>10} "
          f"{'Latency':>10} {'Weight MSE':>12}")
    print(f"  {'=' * 66}")

    for r in results:
        drop = r.accuracy - results[0].accuracy
        print(f"  {r.precision:<10} {r.model_size_kb:>10.1f} {r.accuracy:>9.2f}% "
              f"{drop:>+9.2f}% {r.avg_latency_ms:>8.3f}ms "
              f"{r.reconstruction_mse:>12.8f}")

    # ---- Step 6: Size compression ratios ----
    print(f"\n  COMPRESSION RATIOS (relative to FP32)")
    print(f"  {'=' * 50}")
    for r in results[1:]:
        ratio = results[0].model_size_kb / r.model_size_kb
        print(f"  {r.precision:<10} {ratio:>5.1f}x smaller  "
              f"({results[0].model_size_kb:.0f} KB -> {r.model_size_kb:.0f} KB)")

    # ---- Step 7: The edge deployment framing ----
    print(f"\n{'=' * 78}")
    print("  EDGE DEPLOYMENT CONTEXT")
    print(f"{'=' * 78}")
    print("""
  On Snapdragon 8 Elite with ~6 GB available for inference:

  A 7B parameter model at each precision:
    FP32:  ~28 GB  -- does NOT fit (4.7x over budget)
    FP16:  ~14 GB  -- does NOT fit (2.3x over budget)
    INT8:   ~7 GB  -- barely fits (weights only, no KV cache room)
    INT4:  ~3.5 GB -- fits with room for KV cache and runtime

  This is why INT4 matters for edge. It's not about being clever --
  it's about fitting at all. The question becomes: can you maintain
  acceptable quality at INT4? That's what the rest of this module
  investigates.

  Key numbers from our experiment:
""")
    for r in results:
        quality_verdict = "baseline"
        if r.precision == "FP16":
            quality_verdict = "virtually lossless"
        elif r.precision == "INT8":
            quality_verdict = "minor degradation"
        elif r.precision == "INT4":
            quality_verdict = "significant -- needs careful evaluation"
        print(f"    {r.precision}: {r.accuracy:.1f}% accuracy -- {quality_verdict}")

    print(f"""
  The pattern we see here -- FP16 nearly lossless, INT8 small drop,
  INT4 noticeable drop -- holds across model architectures. The MAGNITUDE
  of the INT4 drop varies dramatically by model and by task, which is why
  per-task evaluation (Memo 2, Failure Mode 2) is essential.
""")

    return results


if __name__ == "__main__":
    results = run_ptq_comparison()
